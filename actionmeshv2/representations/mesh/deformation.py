# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Mesh deformation: animate the reference mesh with the generated nodes.

Each of the K=128 nodes gives a rigid transform from the reference (frame 0) to
frame t: its rotation ``R_k^t (R_k^0)^T`` and the translation that takes ``p_k^0``
to ``p_k^t``.

Skinned by the K nodes alone, the mesh would move in rigid tiles, so it is skinned
by M=1024 joints: the K nodes plus M-K vertices picked by farthest point sampling,
whose transforms are solved as-rigid-as-possible (ARAP, Sorkine & Alexa 2007) with
the nodes as fixed constraints:

    E = sum_(i,j) w_ij |(x_j - x_i) - R_i (g_j - g_i)|^2 + lambda sum_m |x_m - x_m^0|^2

over the edges (i, j) of a joint graph, with g the rest and x the posed joint
positions, w_ij = 1 / |g_j - g_i|^2, and x^0 the positions given by skinning the
joints with the K nodes (the start of the solve). The solve alternates best
rotations (SVD) and positions (one linear system, factorized once). It runs in
float64, with full-precision float32 matmuls elsewhere (no TF32).

Vertices then follow the joints by linear blend skinning, with Gaussian weights of
their geodesic distance to their ``k_nn`` nearest joints. The result is a
``Skinning``. The joints are free transforms, without a skeleton.

Geodesic distances are shortest paths along the mesh edges from each joint. Only
the nearest joints of each vertex and joint are used, so by default the searches
stop once these are found, with the results of full searches (last section of this
file).
"""

import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import scipy
import torch
import trimesh
from actionmeshv2.nodes import transform_points


@dataclass
class Skinning:
    """An animation as linear blend skinning by M joints: a vertex x goes, at frame t,
    to ``sum_i w_i (R_i^t (x - g_i) + p_i^t)`` over its ``k`` joints i; the weight
    missing to 1 keeps it at rest. This is glTF's skinning (``export.skin_glb``).

    Attributes:
        indices: (V, k) joints of each vertex.
        weights: (V, k) their weights.
        rest_positions: (M, 3) joint positions at rest, g.
        positions: (T, M, 3) joint positions at every frame, p.
        rotations: (T, M, 3, 3) joint rotations from the rest pose, R.
    """

    indices: torch.Tensor
    weights: torch.Tensor
    rest_positions: torch.Tensor
    positions: torch.Tensor
    rotations: torch.Tensor

    @torch.no_grad()
    def deform(self, vertices: torch.Tensor, frames_per_batch: int) -> torch.Tensor:
        """(T, V, 3) positions at every frame of the (V, 3) rest vertices this skinning
        was made for (e.g. ``Animation.mesh.vertices``; like glTF, the skinning holds
        only the joints and weights), on its device, ``frames_per_batch`` frames at a
        time."""
        x = vertices.to(self.weights)
        residual = (1.0 - self.weights.sum(dim=1, keepdim=True)).clamp_min(0.0)
        frames = []
        with _no_tf32():
            for rotations, positions in zip(
                self.rotations.split(frames_per_batch),
                self.positions.split(frames_per_batch),
            ):
                posed = residual * x  # the weight missing to 1 keeps the rest position
                for k in range(self.indices.shape[1]):  # R (x - g) + p of each joint
                    joint = self.indices[:, k]
                    moved = torch.einsum(
                        "tvij,vj->tvi",
                        rotations[:, joint],
                        x - self.rest_positions[joint],
                    )
                    posed = posed + self.weights[:, k, None] * (
                        moved + positions[:, joint]
                    )
                frames.append(posed)
        return torch.cat(frames)

    def for_vertices(self, vertex_map: torch.Tensor) -> "Skinning":
        """The skinning of other vertices, vertex i taking the joints of vertex
        ``vertex_map[i]``."""
        return dataclasses.replace(
            self, indices=self.indices[vertex_map], weights=self.weights[vertex_map]
        )

    def transformed(self, matrix: torch.Tensor) -> "Skinning":
        """The skinning in another frame, given the (4, 4) similarity (scale and
        shift) from this one; the rotations are unchanged."""
        with _no_tf32():
            return dataclasses.replace(
                self,
                rest_positions=transform_points(self.rest_positions, matrix),
                positions=transform_points(self.positions, matrix),
            )

    def cpu(self) -> "Skinning":
        """The skinning with every tensor on the CPU."""
        return Skinning(
            *(getattr(self, f.name).cpu() for f in dataclasses.fields(self))
        )


@dataclass
class MeshDeformation:
    """ARAP-densified linear blend skinning (see the module docstring).

    Attributes:
        num_joints: M, joints of the skinning, the K nodes included.
        graph_k_nn: Geodesic neighbors linked to each joint in the ARAP graph.
        num_iterations: ARAP iterations.
        proximity_weight: Pull of the free joints towards their starting position,
            relative to the mean stiffness of the graph.
        k_nn: Nearest joints blended by each vertex (and by each joint at the start).
        sharpness: Concentration of the skinning weights.
        frames_per_batch: Frames skinned at a time by ``Skinning.deform`` (memory
            does not grow with the length).
        fast_geodesics: Stop the geodesic searches early, computing only the distances
            the deformation uses (same results, much faster on large meshes); False:
            the full distance tables.
    """

    num_joints: int = 1024
    graph_k_nn: int = 8
    num_iterations: int = 10
    proximity_weight: float = 0.03
    k_nn: int = 6
    sharpness: float = 3.0
    frames_per_batch: int = 16
    fast_geodesics: bool = True

    @torch.no_grad()
    def solve(
        self,
        vertices: np.ndarray,
        edges: np.ndarray,
        node_indices: torch.Tensor,
        positions: torch.Tensor,
        rotations: torch.Tensor,
    ) -> Skinning:
        """The skinning of the reference mesh by the M joints.

        Args:
            vertices: (V, 3) reference mesh vertices (rest pose).
            edges: (E, 2) mesh edges along which geodesic distances are measured.
            node_indices: (K,) vertex of each node.
            positions: (T, K, 3) node positions; frame 0 is the reference pose, the
                nodes on their vertices.
            rotations: (T, K, 3, 3) node rotations.

        Returns:
            The skinning of the reference vertices, the K nodes as its first joints.
        """
        device, K = positions.device, node_indices.shape[0]
        with _no_tf32():
            rest = torch.as_tensor(vertices, dtype=positions.dtype, device=device)

            # 1. Transforms of the K nodes, rest (frame 0) -> frame t.
            node_rotations = rotations @ rotations[0].transpose(-1, -2)
            node_translations = positions - torch.einsum(
                "tkij,kj->tki", node_rotations, positions[0]
            )

            # 2. The M joints (the K nodes first), their geodesic distances, the
            # skinning weights and the joint graph.
            joint_indices = _pick_joints(rest, node_indices, self.num_joints)
            joint_rest_positions = rest[joint_indices]
            distances = self._distances_to_joints(vertices, edges, joint_indices, K)
            vertex_joints, vertex_weights = _nearest_weights(
                distances, self.k_nn, self.sharpness
            )
            joint_distances = distances[joint_indices]
            graph_edges = self._graph_edges(joint_distances)

            # 3. ARAP solve, from the skinning of the joints by the K nodes, which
            # start exactly on their own transforms.
            start_rotations, start_translations = self._start(
                joint_rest_positions,
                joint_distances[:, :K],
                node_rotations,
                node_translations,
            )
            start_rotations[:, :K] = node_rotations
            start_translations[:, :K] = node_translations
            joint_rotations, joint_translations = self._solve_arap(
                joint_rest_positions,
                graph_edges,
                positions,
                start_rotations,
                start_translations,
            )

            # 4. Joint positions at every frame: joint g goes to p = R g + t.
            joint_positions = joint_translations + torch.einsum(
                "tmij,mj->tmi", joint_rotations, joint_rest_positions
            )
        return Skinning(
            vertex_joints,
            vertex_weights,
            joint_rest_positions,
            joint_positions,
            joint_rotations,
        )

    def _distances_to_joints(
        self,
        vertices: np.ndarray,
        edges: np.ndarray,
        joint_indices: torch.Tensor,
        K: int,
    ) -> torch.Tensor:
        """(V, M) geodesic distances from every vertex to each joint. With
        ``fast_geodesics``, only those used are computed: from each vertex to its
        k_nn nearest joints (skinning weights), and from each joint to its graph_k_nn
        nearest joints (joint graph) and its k_nn nearest nodes (start)."""
        if not self.fast_geodesics:
            return _geodesic_distances(vertices, edges, joint_indices)
        M, joint_rows = len(joint_indices), joint_indices.cpu().numpy()
        nearest = [
            (None, M, self.k_nn),
            (joint_rows, M, self.graph_k_nn + 1),  # the joint itself first
            (joint_rows, K, self.k_nn),
        ]
        return _geodesic_distances(vertices, edges, joint_indices, nearest)

    def _graph_edges(self, joint_distances: torch.Tensor) -> torch.Tensor:
        """(E, 2) joint pairs: each joint to its geodesically nearest joints."""
        num_joints = joint_distances.shape[0]
        distances = torch.minimum(joint_distances, joint_distances.T)
        distances.fill_diagonal_(float("inf"))
        nearest = distances.topk(
            min(self.graph_k_nn, num_joints - 1), dim=1, largest=False
        )
        sources = torch.arange(num_joints, device=distances.device)[:, None]
        edges = torch.stack(
            [sources.expand_as(nearest.indices), nearest.indices], dim=-1
        )
        return edges[torch.isfinite(nearest.values)]

    def _start(
        self,
        joint_rest_positions: torch.Tensor,
        distances: torch.Tensor,
        node_rotations: torch.Tensor,
        node_translations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transforms (rest -> frame t, ``x -> R x + t``) of the M joints skinned by the
        K nodes, given their (M, K) distances: rotations nearest to the blended ones,
        translations that put each joint at its skinned position. The weight missing
        to 1 keeps a joint at rest."""
        indices, nearest = _nearest_weights(distances, self.k_nn, self.sharpness)
        weights = torch.zeros_like(distances).scatter_(1, indices, nearest)
        blended_rotations = torch.einsum("mk,tkij->tmij", weights, node_rotations)
        blended_translations = torch.einsum("mk,tki->tmi", weights, node_translations)
        residual = (1.0 - weights.sum(dim=-1)).clamp_min(0.0)
        positions = (
            torch.einsum("tmij,mj->tmi", blended_rotations, joint_rest_positions)
            + blended_translations
        )
        positions = positions + residual[None, :, None] * joint_rest_positions[None]
        identity = torch.eye(3, dtype=weights.dtype, device=weights.device)
        start_rotations = _nearest_rotation(
            blended_rotations + residual[:, None, None] * identity
        )
        start_translations = positions - torch.einsum(
            "tmij,mj->tmi", start_rotations, joint_rest_positions
        )
        return start_rotations, start_translations

    def _solve_arap(
        self,
        joint_rest_positions: torch.Tensor,
        edges: torch.Tensor,
        targets: torch.Tensor,
        start_rotations: torch.Tensor,
        start_translations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ARAP local/global iterations, the K first joints (the nodes) fixed on their
        (T, K, 3) ``targets``; returns the (T, M) joint rotations and translations."""
        dtype, out_dtype = torch.float64, start_translations.dtype
        num_frames, num_joints = start_translations.shape[:2]
        K = targets.shape[1]
        device = joint_rest_positions.device
        rest = joint_rest_positions.to(dtype)
        src, dst = edges[:, 0], edges[:, 1]
        rest_offsets = rest[dst] - rest[src]
        edge_weights = 1.0 / rest_offsets.square().sum(-1).clamp_min(1e-12)

        # Global step: graph Laplacian on the free joints + proximity pull.
        laplacian = _laplacian(src, dst, edge_weights, num_joints)
        proximity = self.proximity_weight * laplacian.diagonal().mean()
        free = slice(K, None)
        num_free = num_joints - K
        system = laplacian[free, free] + proximity * torch.eye(
            num_free, dtype=dtype, device=device
        )
        cholesky = torch.linalg.cholesky(system)
        fixed = targets.to(dtype)
        fixed_pull = torch.einsum("fk,tkc->tfc", laplacian[free, :K], fixed)

        positions = torch.einsum("tmij,mj->tmi", start_rotations.to(dtype), rest)
        positions = positions + start_translations.to(dtype)
        positions[:, :K] = fixed
        start_free = positions[:, free].clone()

        for _ in range(self.num_iterations):
            rotations = self._best_rotations(
                positions, rest_offsets, edge_weights, src, dst
            )
            rotated = edge_weights[:, None] * torch.einsum(
                "teij,ej->tei", rotations[:, src], rest_offsets
            )
            rhs = torch.zeros_like(positions)
            rhs.index_add_(1, dst, rotated)
            rhs.index_add_(1, src, -rotated)
            rhs = rhs[:, free] - fixed_pull + proximity * start_free
            if num_free > 0:
                solved = torch.cholesky_solve(
                    rhs.permute(1, 0, 2).reshape(num_free, -1), cholesky
                )
                positions[:, free] = solved.reshape(-1, num_frames, 3).permute(1, 0, 2)

        rotations = self._best_rotations(
            positions, rest_offsets, edge_weights, src, dst
        )
        translations = positions - torch.einsum("tmij,mj->tmi", rotations, rest)
        return rotations.to(out_dtype), translations.to(out_dtype)

    @staticmethod
    def _best_rotations(
        positions: torch.Tensor,
        rest_offsets: torch.Tensor,
        edge_weights: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> torch.Tensor:
        """Local step: per joint, the rotation best mapping its rest edges onto the
        posed ones, nearest to sum_j w (x_j - x_i)(g_j - g_i)^T."""
        posed_offsets = positions[:, dst] - positions[:, src]
        covariance = torch.zeros(
            *positions.shape[:2], 3, 3, dtype=positions.dtype, device=positions.device
        )
        covariance.index_add_(
            1,
            src,
            edge_weights[None, :, None, None]
            * posed_offsets[..., :, None]
            * rest_offsets[None, :, None, :],
        )
        return _nearest_rotation(covariance)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _pick_joints(
    vertices: torch.Tensor, node_indices: torch.Tensor, num_joints: int
) -> torch.Tensor:
    """(M,) vertex of each joint: the K nodes, then farthest point samples of the
    vertices (fewer if every vertex position is already covered)."""
    num_joints = min(max(num_joints, node_indices.shape[0]), vertices.shape[0])
    distance = (
        (vertices[:, None] - vertices[node_indices][None]).norm(dim=-1).amin(dim=1)
    )
    picks, gaps = [], []
    for _ in range(num_joints - node_indices.shape[0]):
        index = distance.argmax()[None]
        picks.append(index)
        gaps.append(distance[index])
        distance = torch.minimum(distance, (vertices - vertices[index]).norm(dim=-1))
    if not picks:
        return node_indices
    return torch.cat([node_indices, torch.cat(picks)[torch.cat(gaps) > 0]])


def _nearest_weights(
    distances: torch.Tensor, k_nn: int, sharpness: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """(V, k) nearest joints of each vertex (``k_nn`` at most), by its (V, N) geodesic
    ``distances`` to the joints, and their skinning weights: Gaussian of the distance,
    with a bandwidth of 1/``sharpness`` times the distance to the farthest of them;
    rows sum to 1 (0 for vertices that reach no joint)."""
    nearest, indices = torch.topk(
        distances, k=min(k_nn, distances.shape[1]), dim=1, largest=False
    )
    sq_dist = nearest.square()
    finite = torch.isfinite(sq_dist)
    bandwidth = torch.where(finite, sq_dist, 0).amax(dim=1, keepdim=True)
    bandwidth = (bandwidth / sharpness**2).clamp_min(1e-8)
    selected = torch.exp(-(sq_dist - sq_dist[:, :1]) / (2.0 * bandwidth))
    selected = torch.where(finite, selected, 0)
    selected /= selected.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return indices, selected


def _laplacian(
    src: torch.Tensor, dst: torch.Tensor, weights: torch.Tensor, n: int
) -> torch.Tensor:
    """(n, n) graph Laplacian of the (E,) edges ``src`` - ``dst`` with their weights."""
    laplacian = torch.zeros(n, n, dtype=weights.dtype, device=weights.device)
    for rows, cols, sign in (
        (src, src, 1),
        (dst, dst, 1),
        (src, dst, -1),
        (dst, src, -1),
    ):
        laplacian.index_put_((rows, cols), sign * weights, accumulate=True)
    return laplacian


def _nearest_rotation(matrices: torch.Tensor) -> torch.Tensor:
    """Closest proper rotations (..., 3, 3) to (..., 3, 3) matrices (by SVD)."""
    u, _, vh = torch.linalg.svd(matrices)
    sign = torch.det(u @ vh)
    u = torch.cat([u[..., :2], u[..., 2:] * sign[..., None, None]], dim=-1)
    return u @ vh


@contextmanager
def _no_tf32() -> Iterator[None]:
    """Full-precision float32 matrix multiplies (no TF32) inside the block, whatever
    the global setting (``ActionMeshV2Config.tf32``)."""
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32


# ----------------------------------------------------------------------
# Geodesic distances
# ----------------------------------------------------------------------


def _geodesic_distances(
    vertices: np.ndarray,
    edges: np.ndarray,
    sources: torch.Tensor,
    nearest: list[tuple[np.ndarray | None, int, int]] | None = None,
) -> torch.Tensor:
    """(V, N) shortest-path distances along the mesh edges from every vertex to each
    of the N ``sources`` vertices (infinite across disconnected parts), on the device
    of ``sources``.

    ``nearest``: a list of queries (rows, n, k), each row (a vertex; None: all of
    them) needing its k nearest of the first n sources. The searches then stop
    early, computing only these distances (with the values of the full table; the
    others may be infinite): a first search from every source, far enough for most
    rows, then further searches for the rows still missing some of their k nearest.
    """
    table = _GeodesicTable(vertices, edges, sources)
    if nearest is None:
        table.search(np.arange(len(sources)), np.inf)
        return table.distances
    radius = np.zeros(len(sources))  # first search radius of each source
    for rows, n, k in nearest:
        radius[:n] = np.maximum(radius[:n], table.first_radius(rows, n, k))
    for limit in np.unique(radius):
        table.search(np.flatnonzero(radius == limit), limit)
    for query in nearest:
        table.complete(*query)
    return table.distances


class _GeodesicTable:
    """(V, N) distances along the mesh edges from every vertex to N source vertices,
    each source searched (Dijkstra) up to its own limit, infinite beyond."""

    def __init__(self, vertices: np.ndarray, edges: np.ndarray, sources: torch.Tensor):
        lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        valid = lengths > 0
        self.graph = trimesh.graph.edges_to_coo(
            edges[valid], count=len(vertices), data=lengths[valid]
        ).tocsr()
        self.vertices = vertices
        self.sources = sources.cpu().numpy()
        self.distances = torch.full(
            (len(vertices), len(self.sources)), float("inf"), device=sources.device
        )
        self.limits = np.zeros(len(self.sources))  # how far each source was searched

    def search(self, columns: np.ndarray, limit: float) -> None:
        """Search from the sources ``columns`` up to ``limit``, 128 at a time (scipy
        returns a float64 table)."""
        columns = columns[self.limits[columns] < limit]
        if len(columns) == 0:
            return
        for chunk in np.array_split(columns, -(-len(columns) // 128)):
            found = scipy.sparse.csgraph.dijkstra(
                self.graph, directed=False, indices=self.sources[chunk], limit=limit
            )
            self.distances[:, chunk] = torch.tensor(
                found.T, dtype=torch.float32, device=self.distances.device
            )
        self.limits[columns] = limit

    def first_radius(self, rows: np.ndarray | None, n: int, k: int) -> float:
        """1.25 times the straight-line distance from (a sample of) the rows to their
        k-th nearest of the first n sources, for 90% of them (geodesics are longer)."""
        rows = np.arange(len(self.vertices)) if rows is None else rows
        sample = rows[np.linspace(0, len(rows) - 1, min(len(rows), 4096)).astype(int)]
        tree = scipy.spatial.cKDTree(self.vertices[self.sources[:n]])
        euclid, _ = tree.query(self.vertices[sample], k=min(k, n))
        kth = euclid.reshape(len(sample), -1)[:, -1]
        return 1.25 * float(np.quantile(kth, 0.9))

    def complete(self, rows: np.ndarray | None, n: int, k: int) -> None:
        """Search further until each row has the exact distances to its k nearest of
        the first n sources.

        A source missing from a row is farther than its limit and than its
        straight-line distance, so a row is complete once its k-th distance is below
        ``radius``, every source within ``radius`` of it in a straight line having
        been searched that far. Incomplete rows grow their radius (1.5x, then no limit
        once larger than the mesh).
        """
        k = min(k, n)
        rows = np.arange(len(self.vertices)) if rows is None else rows
        columns = np.arange(n)
        _, components = scipy.sparse.csgraph.connected_components(
            self.graph, directed=False
        )
        parts = components[self.sources[:n]]
        # Rows whose part of the mesh holds fewer than k of the sources: all of them.
        short = np.bincount(parts, minlength=components.max() + 1)[components[rows]] < k
        self.search(columns[np.isin(parts, components[rows[short]])], np.inf)
        rows = rows[~short]

        radius = self.limits[:n].min()  # every source was searched that far
        size = float(np.linalg.norm(np.ptp(self.vertices, axis=0)))
        while True:
            # Incomplete rows (with a margin for the float32 table).
            rows = rows[~(self._kth(rows, n, k) < radius * (1 - 1e-6))]
            if len(rows) == 0:
                return
            radius = 1.5 * radius if 1.5 * radius < size else np.inf
            if np.isfinite(radius):
                gap, _ = scipy.spatial.cKDTree(self.vertices[rows]).query(
                    self.vertices[self.sources[:n]], distance_upper_bound=radius
                )
                self.search(columns[gap <= radius], radius)
            else:
                self.search(columns[np.isin(parts, components[rows])], radius)

    def _kth(self, rows: np.ndarray, n: int, k: int) -> np.ndarray:
        """(R,) k-th smallest distance found from each row to the first n sources,
        65,536 rows at a time (each block is a copy)."""
        kth = []
        for chunk in np.array_split(rows, max(1, -(-len(rows) // 65536))):
            block = self.distances[torch.as_tensor(chunk), :n]
            kth.append(block.topk(k, dim=1, largest=False).values[:, -1].cpu())
        return torch.cat(kth).double().numpy()
