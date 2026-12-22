# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from pathlib import Path

import numpy as np
import torch
import trimesh
from actionmeshv2.nodes import select_nodes
from actionmeshv2.representations.mesh.deformation import (
    _geodesic_distances,
    MeshDeformation,
)
from actionmeshv2.representations.mesh.welding import weld

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


def test_geodesic_complete_handles_zero_first_radius() -> None:
    """Coincident vertices can yield a zero initial radius and must terminate
    with the same nearest distances as a full geodesic search."""
    vertices = np.array([[0.0, 0.0, 0.0]] * 10 + [[1.0, 0.0, 0.0]])
    edges = np.array([[i, 10] for i in range(10)])
    sources = torch.tensor([0, 1, 2, 3, 10])
    nearest = [(None, len(sources), 3)]

    fast = _geodesic_distances(vertices, edges, sources, nearest)
    full = _geodesic_distances(vertices, edges, sources)

    fast_topk = torch.topk(fast, k=3, dim=1, largest=False).values
    full_topk = torch.topk(full, k=3, dim=1, largest=False).values
    assert torch.equal(fast_topk, full_topk)


def test_solve_handles_empty_joint_graph() -> None:
    """Disconnected single-vertex components have no joint-graph edges and
    must not fail Cholesky factorization during ARAP."""
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    edges = np.zeros((0, 2), dtype=np.int64)
    node_indices = torch.tensor([0])
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0]], [[0.5, -0.2, 0.1]]], dtype=torch.float32
    )
    angle = math.pi / 4
    c, s = math.cos(angle), math.sin(angle)
    rot_t1 = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    rotations = torch.stack([torch.eye(3), rot_t1])[:, None]

    skinning = MeshDeformation(num_joints=3).solve(
        vertices, edges, node_indices, positions, rotations
    )

    assert torch.isfinite(skinning.positions).all()
    assert torch.isfinite(skinning.rotations).all()
    assert torch.allclose(skinning.positions[:, :1], positions, atol=1e-6)
    assert torch.allclose(skinning.rotations[:, :1], rotations, atol=1e-6)


def test_fast_geodesics_matches_full_on_kangaroo() -> None:
    """Early-stopped geodesics produce identical skinning to full tables on the
    shipped kangaroo asset."""
    mesh = trimesh.load(ASSETS_DIR / "kangaroo.glb", force="mesh", process=False)
    welded = weld(mesh, 1e-3)
    vertices = np.asarray(welded.mesh.vertices)
    edges = welded.edges()
    node_indices = select_nodes(
        torch.as_tensor(vertices, dtype=torch.float32), 128, 20_480, seed=42
    )
    base_positions = torch.as_tensor(vertices, dtype=torch.float32)[node_indices]
    positions = base_positions[None].repeat(3, 1, 1)
    positions[1] += 0.05
    positions[2] -= 0.03
    rotations = torch.eye(3)[None, None].repeat(3, 128, 1, 1)

    fast = MeshDeformation(fast_geodesics=True).solve(
        vertices, edges, node_indices, positions, rotations
    )
    full = MeshDeformation(fast_geodesics=False).solve(
        vertices, edges, node_indices, positions, rotations
    )

    assert torch.equal(fast.indices, full.indices)
    assert torch.allclose(fast.weights, full.weights)
    assert torch.allclose(fast.positions, full.positions)
    assert torch.allclose(fast.rotations, full.rotations)
