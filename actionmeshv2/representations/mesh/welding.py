# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Mesh welding: one connected surface for the deformation, the input mesh for the output.

Textured meshes duplicate vertices along UV seams, and decimated meshes often have
hairline cracks: their faces form disconnected islands, which geodesic skinning
would move apart. We merge vertices closer than a small tolerance and solve the
skinning on the welded mesh; every input vertex then takes the skinning of its welded
vertex, so that the animated mesh keeps the input's vertex order, faces, UVs and
materials.
"""

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class WeldedMesh:
    """An input mesh welded into one surface, with the maps between the two.

    Attributes:
        mesh: The welded mesh, V_welded vertices: one per cluster of input vertices
            (geometry only).
        vertex_map: (V_input,) integers: ``vertex_map[i]`` is the welded vertex, in
            [0, V_welded), that input vertex i was merged into.
        representatives: (V_welded,) integers: ``representatives[j]`` is the input
            vertex, in [0, V_input), kept as welded vertex j.
        source: The input mesh, V_input vertices.
    """

    mesh: trimesh.Trimesh
    vertex_map: np.ndarray
    representatives: np.ndarray
    source: trimesh.Trimesh

    def edges(self) -> np.ndarray:
        """(E, 2) edges of the welded mesh for geodesic distances: the input edges in
        welded vertex indices, which keeps the edges of faces collapsed by welding."""
        edges = np.sort(self.vertex_map[self.source.edges_unique], axis=1)
        return np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)


def weld(mesh: trimesh.Trimesh, tolerance: float) -> WeldedMesh:
    """Merge vertices closer than ``tolerance`` times the mesh's largest extent.

    Merges chain (a cluster can span several radii); each cluster keeps its first
    vertex, and faces collapsed by the merge are dropped.
    """
    vertices = np.asarray(mesh.vertices)
    radius = tolerance * float(np.ptp(vertices, axis=0).max())
    pairs = cKDTree(vertices).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
        shape=(len(vertices), len(vertices)),
    )
    _, labels = connected_components(graph, directed=False)
    _, first = np.unique(labels, return_index=True)
    faces = labels[np.asarray(mesh.faces)]
    keep = (faces != np.roll(faces, 1, axis=1)).all(axis=1)  # three distinct vertices
    welded = trimesh.Trimesh(vertices[first], faces[keep], process=False)
    return WeldedMesh(
        mesh=welded, vertex_map=labels, representatives=first, source=mesh
    )
