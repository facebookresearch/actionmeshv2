# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Mesh representation, on the TripoSG backbone (see ``representations/base.py``).

- Reference: a given mesh, welded into one surface (``welding.py``), or a mesh
  generated from the first frame by TripoSG image-to-3D, then cleaned (``clean_mesh``).
- Identity: points with normals sampled on the reference, encoded by TripoSG's VAE
  into VecSet latents, with query points shared by the posed copies of one asset
  (synchronized encoding).
- Animated asset: the input mesh, skinned by the joints of ``MeshDeformation``
  (``deformation.py``); ``MeshAnimation.save`` writes it as a GLB (``export.py``).
- Coupled decodes: latents decoded into new meshes by TripoSG.

TripoSG works in a Y-up frame, the frame of the whole pipeline. Animating a given mesh
needs only TripoSG's encoder; generating a mesh and coupled decodes extract meshes
with TripoSG's GPU marching cubes (the ``diso`` package), imported on first use.
"""

import gc
import io
import logging
import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import numpy as np
import torch
import trimesh
from actionmeshv2.nodes import farthest_point_sampling, fit_to_box
from actionmeshv2.representations.base import (
    Animation,
    DEFAULT_FPS,
    Reference,
    Representation,
)
from actionmeshv2.representations.mesh.deformation import MeshDeformation, Skinning
from actionmeshv2.representations.mesh.export import (
    check_glb,
    morph_glb,
    save_meshes,
    skin_glb,
)
from actionmeshv2.representations.mesh.welding import weld, WeldedMesh
from actionmeshv2.video import on_white
from diffusers.utils import logging as diffusers_logging
from PIL import Image
from triposg.models.autoencoders import TripoSGVAEModel

if TYPE_CHECKING:
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

logger: logging.Logger = logging.getLogger(__name__)

NUM_TOKENS = 2048  # tokens L of a VecSet latent
# Mesh extraction from a latent
DECODE_BOUNDS = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005)
OCTREE_DEPTH = 9
# Cells of the finest extraction grid: 63 at the coarsest level, doubled at each level
# (TripoSG assumes 2^depth)
GRID_CELLS = 63 * 2 ** (OCTREE_DEPTH - 6)

ASSET_EXTENSIONS = (".glb", ".obj")  # mesh files ``MeshRepresentation.load`` reads
GLB_FORMATS = ("skinned", "morph")  # how ``MeshAnimation.save`` writes animated.glb


@dataclass
class MeshConfig:
    """Settings of the mesh representation (the defaults are the paper's)."""

    # The reference is scaled into the [-box_extent, box_extent] box (the model frame)
    box_extent: float = 0.95
    # Identity
    num_surface_points: int = 20_480  # points sampled on the reference for the VAE
    num_rigid_copies: int = 12  # P copies averaged into the identity
    copy_scale_range: tuple[float, float] = (1.0, 1.0)  # scale of each copy (off)
    # Node sequence post-processing
    smoothing: float = 0.5  # temporal smoothing of the node positions (0: off)
    # Given mesh: welding, then the mesh deformation
    weld_tolerance: float = 1e-3
    deformation: MeshDeformation = field(default_factory=MeshDeformation)
    # Mesh generated in Video → 4D (TripoSG image-to-3D)
    image_to_3d_steps: int = 50
    image_to_3d_guidance: float = 7.0
    face_decimation: int = 100_000  # faces of the generated mesh
    # Meshes decoded by TripoSG: components with fewer faces than this fraction of the
    # largest are removed, and, in coupled decodes, those far from the nodes
    floaters_threshold: float = 0.02
    far_gap_factor: float = 2.0  # "far": beyond this times the largest node gap


@dataclass
class MeshReference(Reference):
    """The reference mesh (see ``Reference``; its points are the mesh's vertices).

    Attributes:
        mesh: The reference mesh in the model frame: the welded input mesh, or the
            generated mesh.
        welded: The welded input mesh, with its maps to the input (None for a
            generated mesh).
        source_glb: The input GLB file, which ``MeshAnimation.save`` animates (None
            for other inputs).
    """

    mesh: trimesh.Trimesh
    welded: WeldedMesh | None
    source_glb: bytes | None


@dataclass
class MeshAnimation(Animation):
    """Result of ``ActionMeshV2.animate`` with the mesh representation (see
    ``Animation``).

    Attributes:
        mesh: The animated mesh at rest: the input mesh, or the generated reference
            mesh in Video → 4D.
        vertices: (T, V, 3) its vertices at every frame (same vertex order).
        skinning: The animation as skinning of ``mesh`` by the joints of
            ``MeshDeformation`` (``vertices`` and the skinned ``animated.glb`` come
            from it).
        source_glb: The input GLB file, which ``save`` animates (None: ``mesh`` is
            exported).
    """

    mesh: trimesh.Trimesh
    vertices: np.ndarray
    skinning: Skinning
    source_glb: bytes | None = None

    def meshes(self) -> list[trimesh.Trimesh]:
        """The animated mesh at every frame, as separate meshes."""
        meshes = []
        for vertices in self.vertices:
            mesh = self.mesh.copy()
            mesh.vertices = vertices
            meshes.append(mesh)
        return meshes

    def save(
        self,
        output_dir: str,
        fps: float = DEFAULT_FPS,
        save_frames: bool = False,
        glb_format: str = "skinned",
    ) -> None:
        """Write ``animated.glb``, ``nodes.npz`` and, optionally, ``frames/mesh_###.glb``.

        Args:
            output_dir: Output folder, created if missing.
            fps: Playback rate of ``animated.glb``.
            save_frames: Also write the mesh of every frame.
            glb_format: "skinned": a glTF skin by the 1,024 joints of the deformation
                (up to 4 per vertex, read by every glTF viewer; frame 0 exact, the
                others a close approximation), its size growing with joints x frames.
                "morph": one morph target per frame, exact, its size growing with
                vertices x frames.
        """
        if glb_format not in GLB_FORMATS:
            raise ValueError(f"glb_format must be one of {GLB_FORMATS}")
        self.save_nodes(output_dir)
        source_glb = self.source_glb or self.mesh.export(file_type="glb")
        if glb_format == "morph":
            glb = morph_glb(source_glb, self.vertices, fps)
        else:
            glb = skin_glb(source_glb, self.skinning, fps)
        with open(os.path.join(output_dir, "animated.glb"), "wb") as f:
            f.write(glb)
        if save_frames:
            save_meshes(self.meshes(), os.path.join(output_dir, "frames"))


class MeshRepresentation(Representation):
    """Meshes, on TripoSG (see the module docstring).

    Args:
        weights_dir, device, config, dtype, verbose, offload: See ``Representation``.
        triposg_dir: Local TripoSG weights (``VAST-AI/TripoSG`` layout).
    """

    name = "mesh"
    config: MeshConfig

    def __init__(
        self,
        weights_dir: str,
        triposg_dir: str,
        device: torch.device,
        config: MeshConfig,
        dtype: torch.dtype,
        verbose: bool,
        offload: bool,
    ):
        super().__init__(weights_dir, device, config, dtype, verbose, offload)
        self.triposg_dir = triposg_dir
        with _quiet_diffusers():
            self.vae = TripoSGVAEModel.from_pretrained(triposg_dir, subfolder="vae")
        self.vae = self.vae.to(self.idle_device).eval()

    @property
    def identity_models(self) -> tuple[Any, ...]:
        """See ``Representation.identity_models``."""
        return self.decoupler, self.vae

    @property
    def coupling_models(self) -> tuple[Any, ...]:
        """See ``Representation.coupling_models``."""
        return self.coupler, self.vae

    # ------------------------------------------------------------------
    # Reference mesh, in the model frame
    # ------------------------------------------------------------------

    def load(self, asset: str | trimesh.Trimesh) -> MeshReference:
        """Reference of a given mesh or GLB/OBJ file (see ``Representation.load``; the
        file is checked by ``check_mesh_file``): welded into one surface, scaled into
        the box."""
        source_glb = None
        if isinstance(asset, str):
            check_mesh_file(asset)
            if asset.lower().endswith(".glb"):
                with open(asset, "rb") as f:
                    source_glb = f.read()
            asset = trimesh.load(asset, force="mesh", process=False)
        asset = _gltf_material(asset)
        welded = weld(asset, self.config.weld_tolerance)
        model_from_asset = fit_to_box(
            torch.as_tensor(welded.mesh.vertices), self.config.box_extent
        )
        mesh = welded.mesh.copy()
        mesh.apply_transform(model_from_asset.numpy())
        if self.verbose:
            logger.info(
                f"Asset: {len(asset.vertices)} vertices, {len(welded.mesh.vertices)} after welding"
            )
        return MeshReference(
            points=self._points(mesh),
            asset_indices=welded.representatives,
            model_from_asset=model_from_asset,
            mesh=mesh,
            welded=welded,
            source_glb=source_glb,
        )

    @torch.no_grad()
    def generate(self, image: Image.Image, seed: int) -> MeshReference:
        """Reference mesh generated from an image by TripoSG (see
        ``Representation.generate``), cleaned (``clean_mesh``) and scaled into the box."""
        config, pipeline = self.config, self.image_to_3d
        with (
            self._on_device(pipeline),
            _reuse_decoder_kv_cache(pipeline.vae),
            _quiet_triposg(),
        ):
            _, meshes = pipeline(
                image=on_white(image),
                num_inference_steps=config.image_to_3d_steps,
                num_tokens=NUM_TOKENS,
                guidance_scale=config.image_to_3d_guidance,
                generator=torch.Generator(device=self.device).manual_seed(seed),
                return_dict=False,
            )
        mesh = clean_mesh(
            meshes[0],
            face_decimation=config.face_decimation,
            floaters_threshold=config.floaters_threshold,
            bound=config.box_extent,
        )
        return MeshReference(
            points=self._points(mesh),
            asset_indices=np.arange(len(mesh.vertices)),
            model_from_asset=torch.eye(4, dtype=torch.float64),
            mesh=mesh,
            welded=None,
            source_glb=None,
        )

    @torch.no_grad()
    def _load_image_to_3d(self) -> "TripoSGPipeline":
        """TripoSG image-to-3D in float16, without diffusers' loading messages."""
        # Imports diso (installed apart).
        from triposg.pipelines.pipeline_triposg import TripoSGPipeline

        with _quiet_diffusers():
            pipeline = TripoSGPipeline.from_pretrained(self.triposg_dir)
            pipeline = pipeline.to(torch.float16).to(self.idle_device)
        pipeline.set_progress_bar_config(desc="TripoSG", disable=not self.verbose)
        return pipeline

    def _points(self, mesh: trimesh.Trimesh) -> torch.Tensor:
        """(V, 3) float32 vertices of a mesh, on the device."""
        return torch.as_tensor(mesh.vertices, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------
    # Decoupling: VecSet latents of the identity
    # ------------------------------------------------------------------

    def sample_surface(
        self, reference: MeshReference, num_points: int, seed: int
    ) -> torch.Tensor:
        """(N, 6) points sampled on the reference mesh, with their face normals."""
        mesh = reference.mesh
        points, faces = trimesh.sample.sample_surface(mesh, count=num_points, seed=seed)
        surface = np.concatenate([points, mesh.face_normals[faces]], axis=1)
        return torch.as_tensor(surface, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def encode(
        self, surfaces: torch.Tensor, group_size: int, seed: int
    ) -> torch.Tensor:
        """(B, L, 64) VecSet latents of (B, N, 6) surfaces (see
        ``Representation.encode``): the L query points of each group are picked by FPS
        on its first surface, among 4L points drawn with ``seed``."""
        surfaces = surfaces.to(self.device, torch.float32)
        num_points = surfaces.shape[1]
        presampled = np.random.default_rng(seed).choice(
            num_points, 4 * NUM_TOKENS, replace=4 * NUM_TOKENS > num_points
        )
        indices = farthest_point_sampling(
            surfaces[::group_size, presampled, :3], NUM_TOKENS
        )
        indices = torch.as_tensor(presampled, device=indices.device)[indices]
        indices = indices.repeat_interleave(group_size, dim=0)

        queries = torch.gather(
            surfaces, 1, indices[..., None].expand(-1, -1, surfaces.shape[-1])
        )
        moments = self.vae.quant(
            self.vae.encoder(self._embed(queries), self._embed(surfaces))
        )
        return moments.chunk(2, dim=-1)[0]  # posterior mean

    def _embed(self, surfaces: torch.Tensor) -> torch.Tensor:
        """Frequency-embedded positions, then the normals."""
        c = self.vae.config.in_channels
        return torch.cat([self.vae.embedder(surfaces[..., :c]), surfaces[..., c:]], -1)

    # ------------------------------------------------------------------
    # Coupling: the identity decoded in new meshes
    # ------------------------------------------------------------------

    def couple(
        self,
        identity: torch.Tensor,
        positions: torch.Tensor,
        rotations: torch.Tensor,
        asset_from_model: torch.Tensor,
    ) -> list[trimesh.Trimesh]:
        """Meshes of the identity in the poses (see ``Representation.couple``):
        decoded by TripoSG and cleaned in the model frame, then mapped to the asset
        frame."""
        meshes = self.decode(self._coupled_latents(identity, positions, rotations))
        return [
            clean_mesh(
                mesh,
                floaters_threshold=self.config.floaters_threshold,
                node_positions=pose,
                far_gap_factor=self.config.far_gap_factor,
            ).apply_transform(asset_from_model.numpy())
            for mesh, pose in zip(meshes, positions)
        ]

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> list[trimesh.Trimesh]:
        """One mesh per (L, 64) latent of (B, L, 64) ``latents`` (empty where
        extraction fails), in float32."""
        meshes = []
        for latent in latents.float().split(1):
            try:
                with torch.autocast(latent.device.type, enabled=False):
                    meshes.append(self._extract(latent))
            except (ValueError, RuntimeError):
                meshes.append(trimesh.Trimesh())
        return meshes

    def _extract(self, latent: torch.Tensor) -> trimesh.Trimesh:
        """Mesh of a (1, L, 64) latent by coarse-to-fine dual marching cubes, on GPU
        (empty if there is no surface)."""
        # Imports diso (installed apart).
        from triposg.inference_utils import flash_extract_geometry

        attention = self.vae.decoder.blocks[-1].attn2
        processor = attention.processor
        self.vae.set_flash_decoder()
        try:
            with _reuse_decoder_kv_cache(self.vae), _quiet_triposg():
                ((vertices, faces),) = flash_extract_geometry(
                    latent, self.vae, bounds=DECODE_BOUNDS, octree_depth=OCTREE_DEPTH
                )
        finally:
            attention.processor = processor
            gc.collect()  # frees diso's GPU buffers
        if vertices is None:
            return trimesh.Trimesh()
        bbox_min = np.asarray(DECODE_BOUNDS[:3], dtype=np.float32)
        scale = 2**OCTREE_DEPTH / GRID_CELLS
        vertices = ((vertices - bbox_min) * scale + bbox_min).astype(np.float32)
        return trimesh.Trimesh(vertices, faces)

    # ------------------------------------------------------------------
    # Animated mesh, in the frame of the input mesh
    # ------------------------------------------------------------------

    def animate(
        self,
        reference: MeshReference,
        node_indices: torch.Tensor,
        positions: torch.Tensor,
        rotations: torch.Tensor,
        animation: Animation,
    ) -> MeshAnimation:
        """The input mesh animated by the nodes (see ``Representation.animate``): the
        skinning by the joints is solved on the reference (model frame), then applied
        to the input mesh in the asset frame."""
        welded, deformation = reference.welded, self.config.deformation
        # MPS cannot run the double-precision deformation solve.
        device = torch.device("cpu") if self.device.type == "mps" else self.device
        mesh = welded.source if welded is not None else reference.mesh
        edges = welded.edges() if welded is not None else reference.mesh.edges_unique
        solved = deformation.solve(  # of the reference, in the model frame
            np.asarray(reference.mesh.vertices),
            edges,
            node_indices.to(device),
            positions.to(device),
            rotations.to(device),
        )
        if welded is not None:  # each input vertex takes its welded vertex's joints
            solved = solved.for_vertices(
                torch.as_tensor(welded.vertex_map, device=device)
            )
        skinning = solved.transformed(torch.linalg.inv(reference.model_from_asset))
        vertices = skinning.deform(
            torch.as_tensor(mesh.vertices, device=device),
            deformation.frames_per_batch,
        )
        return MeshAnimation(
            **vars(animation),  # the node sequence and the identity
            mesh=mesh,
            vertices=vertices.cpu().numpy(),
            skinning=skinning.cpu(),
            source_glb=reference.source_glb,
        )


# ----------------------------------------------------------------------
# Input meshes
# ----------------------------------------------------------------------


def check_mesh_file(path: str) -> None:
    """Raise unless ``path`` is a file that ``MeshRepresentation.load`` reads: an OBJ,
    or a GLB that ``check_glb`` accepts (``FileNotFoundError`` if missing, else
    ``ValueError``)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    if not path.lower().endswith(ASSET_EXTENSIONS):
        raise ValueError(
            f"{path}: a mesh must be a GLB or OBJ file (a PLY file holds 3D "
            "Gaussians: use the gaussians representation)"
        )
    if path.lower().endswith(".glb"):
        with open(path, "rb") as f:
            check_glb(f.read())


def _gltf_material(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """The mesh with its OBJ material (``SimpleMaterial``), if it has one, as a
    non-metallic glTF material: trimesh's own conversion leaves ``metallicFactor``
    unset, which glTF reads as 1 (fully metallic)."""
    material = getattr(mesh.visual, "material", None)
    if not isinstance(material, trimesh.visual.material.SimpleMaterial):
        return mesh
    mesh = mesh.copy()
    mesh.visual.material = material.to_pbr()
    mesh.visual.material.metallicFactor = 0.0
    return mesh


# ----------------------------------------------------------------------
# Mesh cleaning
# ----------------------------------------------------------------------


def clean_mesh(
    mesh: trimesh.Trimesh,
    face_decimation: int | None = None,
    floaters_threshold: float = 0.0,
    node_positions: torch.Tensor | None = None,
    far_gap_factor: float = 0.0,
    bound: float = 0.0,
) -> trimesh.Trimesh:
    """Clean a generated or decoded mesh: merge duplicate vertices and drop degenerate
    faces, then run the optional steps below.

    Args:
        mesh: The mesh, modified in place.
        face_decimation: Decimate to this many faces (None: off).
        floaters_threshold: Remove the connected components with fewer faces than this
            fraction of the largest one (0: off).
        node_positions: (K, 3) nodes the mesh was decoded in, for ``far_gap_factor``.
        far_gap_factor: Remove the components farther from ``node_positions`` than
            this times the largest gap between nodes (0: off).
        bound: Scale the mesh into the [-bound, bound] box (0: off).

    Returns:
        The cleaned mesh: ``mesh`` itself, or a new mesh after decimation or the
        removal of components.
    """
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if face_decimation is not None and len(mesh.faces) > face_decimation:
        mesh = mesh.simplify_quadric_decimation(face_count=face_decimation)
    if floaters_threshold > 0 or (node_positions is not None and far_gap_factor > 0):
        mesh = _remove_floaters(
            mesh, floaters_threshold, node_positions, far_gap_factor
        )
    if bound > 0:
        lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
        mesh.vertices -= (lo + hi) / 2.0
        size = (mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)).max()
        if size > 0:
            mesh.vertices *= 2.0 / size
        mesh.apply_scale(bound)
    return mesh


def _remove_floaters(
    mesh: trimesh.Trimesh,
    threshold: float,
    node_positions: torch.Tensor | None,
    far_gap_factor: float,
) -> trimesh.Trimesh:
    """Drop small connected components, and those far from the nodes."""
    components = mesh.split(only_watertight=False)
    if len(components) <= 1:
        return mesh
    num_faces = np.array([len(c.faces) for c in components])
    far = np.zeros(len(components), dtype=bool)
    if node_positions is not None and far_gap_factor > 0:
        nodes = torch.as_tensor(node_positions).double().cpu()
        centroids = torch.from_numpy(np.stack([c.centroid for c in components]))
        node_gap = torch.cdist(nodes, nodes).fill_diagonal_(float("inf")).amin(1).max()
        far = (
            torch.cdist(centroids, nodes).amin(1) > far_gap_factor * node_gap
        ).numpy()
        far[num_faces.argmax()] = False
    min_faces = int(num_faces.max() * threshold)
    kept = [
        c for c, n, f in zip(components, num_faces, far) if n >= min_faces and not f
    ]
    return trimesh.util.concatenate(kept) if kept else mesh


# ----------------------------------------------------------------------
# TripoSG helpers
# ----------------------------------------------------------------------


@contextmanager
def _quiet_triposg() -> Iterator[None]:
    """No TripoSG prints (the shape of its extraction grids), nor its warning on
    indexing with a list of slices."""
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Using a non-tuple sequence")
        yield


@contextmanager
def _quiet_diffusers() -> Iterator[None]:
    """No diffusers messages or progress bars while loading."""
    verbosity = diffusers_logging.get_verbosity()
    diffusers_logging.set_verbosity_error()
    diffusers_logging.disable_progress_bar()
    try:
        yield
    finally:
        diffusers_logging.set_verbosity(verbosity)
        diffusers_logging.enable_progress_bar()


@contextmanager
def _reuse_decoder_kv_cache(vae: TripoSGVAEModel) -> Iterator[None]:
    """Compute the decoder's latent self-attention once per extraction, not at every
    chunk of query points (same results)."""
    decoder = vae.decoder
    forward = decoder.forward
    caches: dict[int, torch.Tensor] = {}

    def cached_forward(
        sample: torch.Tensor,
        queries: torch.Tensor,
        kv_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if kv_cache is None:
            kv_cache = caches.get(sample.shape[0])
        logits, caches[sample.shape[0]] = forward(sample, queries, kv_cache)
        return logits, caches[sample.shape[0]]

    decoder.forward = cached_forward
    try:
        yield
    finally:
        del decoder.forward
