# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Outputs: the animated GLB, and per-frame meshes.

The animation is added to the input GLB, its materials, textures and nodes
untouched, in one of two forms:

- ``skin_glb`` (the default): a glTF skin with the M joints of ``deformation.py``,
  one translation and rotation per frame each, and each vertex weighted by its
  nearest joints. Its size grows with joints x frames, plus the weights once; glTF
  viewers replay the linear blend skinning, normals included.
- ``morph_glb``: one morph target per frame (its offset from the GLB's own
  vertices) and a weights animation playing them in turn. Exact; its size grows
  with vertices x frames. Blender imports the targets as shape keys.

``load_animated_glb`` reads either back as the vertices of every frame.
"""

import functools
import json
import os
import struct
from typing import Any

import numpy as np
import trimesh
from actionmeshv2.representations.base import DEFAULT_FPS
from actionmeshv2.representations.mesh.deformation import Skinning

_GLB_MAGIC, _GLB_VERSION = 0x46546C67, 2
_JSON_CHUNK, _BIN_CHUNK = 0x4E4F534A, 0x004E4942
_ARRAY_BUFFER = 34962
_DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_COMPONENT_TYPES = {np.dtype(dtype): code for code, dtype in _DTYPES.items()}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# ----------------------------------------------------------------------
# Writing the animation: skin (default) or morph targets
# ----------------------------------------------------------------------


def skin_glb(
    source_glb: bytes,
    skinning: Skinning,
    fps: float = DEFAULT_FPS,
    influences: int = 4,
) -> bytes:
    """Add the skinning of a GLB with one mesh primitive, as a glTF skin.

    The glTF joints are a static root (for the weight missing to 1) and, as its
    children, the M joints of the skinning at their rest positions, each animated
    with its position and rotation at every frame.

    Args:
        source_glb: GLB bytes that ``check_glb`` accepts.
        skinning: The skinning of the primitive's vertices, in its space and
            vertex order.
        fps: Playback rate.
        influences: Joints per vertex: 4 (every glTF viewer) keeps the 4 largest
            weights, renormalized; 8 keeps all of them (some viewers read 4 only).

    Returns:
        The skinned GLB.
    """
    gltf, binary = _unpack_glb(source_glb)
    primitive, mesh_node = _single_primitive(gltf)
    indices, weights, rest, positions, rotations = (
        getattr(skinning, name).cpu().numpy()
        for name in ("indices", "weights", "rest_positions", "positions", "rotations")
    )
    num_vertices = gltf["accessors"][primitive["attributes"]["POSITION"]]["count"]
    if indices.shape[0] != num_vertices:
        raise ValueError(
            f"skinning of {indices.shape[0]} vertices, the GLB has {num_vertices}"
        )
    builder = _BinaryBuilder(binary, gltf["bufferViews"], gltf["accessors"])

    joints, weights = _vertex_influences(indices, weights, influences)
    for i in range(influences // 4):
        group = slice(4 * i, 4 * i + 4)
        primitive["attributes"][f"JOINTS_{i}"] = builder.add(
            joints[:, group], "VEC4", _ARRAY_BUFFER
        )
        primitive["attributes"][f"WEIGHTS_{i}"] = builder.add(
            weights[:, group], "VEC4", _ARRAY_BUFFER
        )

    # Joints: the root, then the M joints at their rest positions (rotation identity).
    root, rest = len(gltf["nodes"]), rest.astype(np.float32)
    joint_nodes = range(root + 1, root + 1 + len(rest))
    gltf["nodes"].append({"name": "joints", "children": list(joint_nodes)})
    gltf["nodes"] += [
        {"name": f"joint_{m}", "translation": position.tolist()}
        for m, position in enumerate(rest)
    ]
    gltf["scenes"][gltf.get("scene", 0)]["nodes"].append(root)
    inverse_binds = np.tile(np.eye(4, dtype=np.float32), (len(rest) + 1, 1, 1))
    inverse_binds[1:, :3, 3] = -rest
    gltf["skins"] = [
        {
            "joints": [root, *joint_nodes],
            # glTF matrices are column-major.
            "inverseBindMatrices": builder.add(
                inverse_binds.transpose(0, 2, 1).reshape(-1, 16), "MAT4"
            ),
            "skeleton": root,
        }
    ]
    gltf["nodes"][mesh_node]["skin"] = 0
    gltf["animations"] = [
        _skin_animation(builder, joint_nodes, positions, rotations, fps)
    ]
    gltf["buffers"][0]["byteLength"] = builder.byte_length
    return _pack_glb(gltf, builder.binary())


def _skin_animation(
    builder: "_BinaryBuilder",
    joint_nodes: range,
    positions: np.ndarray,
    rotations: np.ndarray,
    fps: float,
) -> dict[str, Any]:
    """glTF animation of the joint nodes, from their (T, M, 3) positions and
    (T, M, 3, 3) rotations: one translation and one rotation channel per joint."""
    times = np.arange(len(positions), dtype=np.float32) / np.float32(fps)
    times = builder.add(times, "SCALAR", bounds=True)
    tracks = {
        "translation": (positions.transpose(1, 0, 2), "VEC3"),
        "rotation": (_quaternions(rotations).transpose(1, 0, 2), "VEC4"),
    }
    samplers, channels = [], []
    for path, (values, accessor_type) in tracks.items():
        values = np.ascontiguousarray(values, dtype=np.float32)  # (M, T, C)
        view = builder.add_view(values)
        for m, node in enumerate(joint_nodes):
            output = builder.add_accessor(
                view, values[m], accessor_type, offset=m * values[m].nbytes
            )
            channels.append(
                {"sampler": len(samplers), "target": {"node": node, "path": path}}
            )
            samplers.append(
                {"input": times, "output": output, "interpolation": "LINEAR"}
            )
    return {"name": "deformation", "samplers": samplers, "channels": channels}


def _vertex_influences(
    indices: np.ndarray, weights: np.ndarray, influences: int
) -> tuple[np.ndarray, np.ndarray]:
    """(V, influences) skin joints (0: the root, m + 1: joint m) and weights of each
    vertex, the largest first, summing to 1."""
    if influences not in (4, 8):
        raise ValueError(f"influences must be 4 or 8, got {influences}")
    weights = weights.astype(np.float64)
    residual = np.clip(1.0 - weights.sum(axis=1, keepdims=True), 0.0, 1.0)
    root = np.zeros_like(indices[:, :1])
    joints = np.concatenate([indices + 1, root], axis=1)
    weights = np.concatenate([weights, residual], axis=1)
    order = np.argsort(-weights, axis=1, kind="stable")[:, :influences]
    joints = np.take_along_axis(joints, order, axis=1)
    weights = np.take_along_axis(weights, order, axis=1)
    if joints.shape[1] < influences:
        padding = influences - joints.shape[1]
        joints = np.pad(joints, ((0, 0), (0, padding)))
        weights = np.pad(weights, ((0, 0), (0, padding)))
    weights /= weights.sum(axis=1, keepdims=True)
    return joints.astype(np.uint16), weights.astype(np.float32)


def _quaternions(rotations: np.ndarray) -> np.ndarray:
    """(T, M, 4) glTF quaternions (x, y, z, w) of (T, M, 3, 3) rotations, the sign
    of each kept continuous over time."""
    m = rotations.astype(np.float64)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    # 2|w|, 2|x|, 2|y|, 2|z| (square roots of 4w^2, 4x^2, 4y^2, 4z^2). Each row of
    # candidates is the quaternion computed from one component, accurate where that
    # component is large: the largest is kept (Shepperd's method).
    magnitudes = np.sqrt(
        np.maximum(
            0.0,
            np.stack(
                [
                    1 + m00 + m11 + m22,
                    1 + m00 - m11 - m22,
                    1 - m00 + m11 - m22,
                    1 - m00 - m11 + m22,
                ],
                axis=-1,
            ),
        )
    )
    candidates = np.stack(
        [
            np.stack([magnitudes[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], -1),
            np.stack([m21 - m12, magnitudes[..., 1] ** 2, m10 + m01, m02 + m20], -1),
            np.stack([m02 - m20, m10 + m01, magnitudes[..., 2] ** 2, m12 + m21], -1),
            np.stack([m10 - m01, m20 + m02, m21 + m12, magnitudes[..., 3] ** 2], -1),
        ],
        axis=-2,
    ) / (2.0 * np.maximum(magnitudes[..., None], 0.1))
    best = magnitudes.argmax(axis=-1)[..., None, None]
    wxyz = np.take_along_axis(candidates, best, axis=-2)[..., 0, :]
    wxyz /= np.linalg.norm(wxyz, axis=-1, keepdims=True)
    for t in range(1, len(wxyz)):
        flip = np.sum(wxyz[t] * wxyz[t - 1], axis=-1) < 0
        wxyz[t, flip] *= -1
    return wxyz[..., [1, 2, 3, 0]].astype(np.float32)


def morph_glb(
    source_glb: bytes, vertices: np.ndarray, fps: float = DEFAULT_FPS
) -> bytes:
    """Add a vertex animation to a GLB with one mesh primitive.

    Args:
        source_glb: GLB bytes that ``check_glb`` accepts.
        vertices: (T, V, 3) positions of the primitive's vertices at every frame,
            in its own space and vertex order.
        fps: Playback rate.

    Returns:
        The animated GLB. If the primitive has normals, they are morphed too
        (smoothed across vertices duplicated along UV seams).
    """
    gltf, binary = _unpack_glb(source_glb)
    primitive, mesh_node = _single_primitive(gltf)
    meshes = gltf["meshes"]
    attributes = primitive["attributes"]
    base_vertices = _read_accessor(gltf, binary, attributes["POSITION"])
    faces = _triangle_faces(gltf, binary, primitive)
    vertices = np.asarray(vertices, dtype=np.float32)
    if vertices.shape[1:] != base_vertices.shape:
        raise ValueError(
            f"vertices must be (T, {len(base_vertices)}, 3), got {vertices.shape}"
        )

    normals = base_normals = None
    if "NORMAL" in attributes:
        # Accumulate on positions welded across UV seams, so that both copies of a
        # seam vertex get the same normal.
        _, first, welded = np.unique(
            base_vertices, axis=0, return_index=True, return_inverse=True
        )
        welded = welded.reshape(-1)
        normals = _vertex_normals(vertices[:, first], welded[faces])[:, welded]
        base_normals = _read_accessor(gltf, binary, attributes["NORMAL"])

    builder = _BinaryBuilder(binary, gltf["bufferViews"], gltf["accessors"])
    primitive["targets"] = []
    for t in range(len(vertices)):
        target = {
            "POSITION": builder.add(
                vertices[t] - base_vertices, "VEC3", _ARRAY_BUFFER, bounds=True
            )
        }
        if normals is not None:
            target["NORMAL"] = builder.add(
                normals[t] - base_normals, "VEC3", _ARRAY_BUFFER
            )
        primitive["targets"].append(target)
    meshes[0]["weights"] = [0.0] * len(vertices)
    meshes[0].setdefault("extras", {})["targetNames"] = [
        f"Frame_{t}" for t in range(len(vertices))
    ]

    gltf["animations"] = [_morph_animation(builder, mesh_node, len(vertices), fps)]
    gltf["buffers"][0]["byteLength"] = builder.byte_length
    return _pack_glb(gltf, builder.binary())


def _morph_animation(
    builder: "_BinaryBuilder", mesh_node: int, num_frames: int, fps: float
) -> dict[str, Any]:
    """glTF animation of the mesh's morph weights: keyframe t activates target t only,
    and linear interpolation blends neighbors."""
    times = np.arange(num_frames, dtype=np.float32) / np.float32(fps)
    weights = np.eye(num_frames, dtype=np.float32).reshape(-1)
    return {
        "name": "deformation",
        "samplers": [
            {
                "input": builder.add(times, "SCALAR", bounds=True),
                "output": builder.add(weights, "SCALAR"),
                "interpolation": "LINEAR",
            }
        ],
        "channels": [{"sampler": 0, "target": {"node": mesh_node, "path": "weights"}}],
    }


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(T, V, 3) area-weighted unit vertex normals; isolated vertices point +Y."""
    corners = vertices[:, faces]
    face_normals = np.cross(
        corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0]
    )
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, (slice(None), faces[:, corner]), face_normals)
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    up = np.array([0.0, 1.0, 0.0], dtype=vertices.dtype)
    return np.where(length > 1e-12, normals / np.maximum(length, 1e-12), up)


def check_glb(glb: bytes) -> None:
    """Raise a ValueError unless ``skin_glb`` and ``morph_glb`` can animate this GLB:
    one mesh with one primitive, in a scene node; no required glTF extension (such
    as compression); no morph targets, skin or animation; and no transform on the
    mesh's node or its parents."""
    _single_primitive(_unpack_glb(glb)[0])


def _single_primitive(gltf: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """The only mesh primitive of a GLB and the index of its node, checked to be
    animatable (see ``check_glb``)."""
    meshes = gltf.get("meshes", [])
    if gltf.get("extensionsRequired"):
        raise ValueError(
            f"unsupported required extensions {gltf['extensionsRequired']}"
        )
    if len(meshes) != 1 or len(meshes[0]["primitives"]) != 1:
        raise ValueError("the GLB must have exactly one mesh with one primitive")
    primitive = meshes[0]["primitives"][0]
    if gltf.get("animations") or gltf.get("skins") or "targets" in primitive:
        raise ValueError("the GLB already has morph targets, skins or animations")
    nodes = gltf.get("nodes", [])
    mesh_node = next((i for i, node in enumerate(nodes) if node.get("mesh") == 0), None)
    if mesh_node is None:
        raise ValueError("the GLB's mesh is in no scene node")
    parents = {c: p for p, node in enumerate(nodes) for c in node.get("children", [])}
    index: int | None = mesh_node
    while index is not None:
        if not np.allclose(_node_matrix(nodes[index]), np.eye(4), atol=1e-6):
            raise ValueError(
                "the GLB's mesh node (or a parent node) has a transform: apply it to "
                "the mesh first (in Blender: Object > Apply > All Transforms)"
            )
        index = parents.get(index)
    return primitive, mesh_node


def _node_matrix(node: dict[str, Any]) -> np.ndarray:
    """(4, 4) local transform of a glTF node (its matrix, or translation x rotation x
    scale)."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    matrix = np.eye(4)
    matrix[:3, :3] = _matrices(np.zeros((1, 3)), np.array([[x, y, z, w]]))[0, :3, :3]
    matrix[:3, :3] *= np.asarray(node.get("scale", [1.0, 1.0, 1.0]))
    matrix[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
    return matrix


# ----------------------------------------------------------------------
# Reading it back
# ----------------------------------------------------------------------


def load_animated_glb(glb: bytes) -> tuple[np.ndarray, np.ndarray, float]:
    """Read back an ``animated.glb`` written by ActionMeshV2, skinned or with morph
    targets.

    Returns:
        vertices: (T, V, 3) positions at every frame.
        faces: (F, 3) triangles.
        fps: Playback rate.
    """
    skinned = "skins" in _unpack_glb(glb)[0]
    return _load_skinned_glb(glb) if skinned else _load_morph_glb(glb)


def _load_skinned_glb(glb: bytes) -> tuple[np.ndarray, np.ndarray, float]:
    """Replay the skin animation of a GLB written by ``skin_glb``, as a glTF
    viewer does (joint matrices times inverse bind matrices, blended per vertex).

    Returns:
        vertices: (T, V, 3) positions at every keyframe.
        faces: (F, 3) triangles.
        fps: Playback rate.
    """
    gltf, binary = _unpack_glb(glb)
    primitive = gltf["meshes"][0]["primitives"][0]
    attributes = primitive["attributes"]
    rest = _read_accessor(gltf, binary, attributes["POSITION"]).astype(np.float64)
    faces = _triangle_faces(gltf, binary, primitive)
    groups = range(sum(key.startswith("JOINTS_") for key in attributes))
    joints = np.concatenate(
        [_read_accessor(gltf, binary, attributes[f"JOINTS_{i}"]) for i in groups], 1
    ).astype(np.int64)
    weights = np.concatenate(
        [_read_accessor(gltf, binary, attributes[f"WEIGHTS_{i}"]) for i in groups], 1
    ).astype(np.float64)
    skin = gltf["skins"][0]
    inverse_binds = _read_accessor(gltf, binary, skin["inverseBindMatrices"])
    inverse_binds = inverse_binds.reshape(-1, 4, 4).transpose(0, 2, 1)

    times, translations, rotations = _node_tracks(gltf, binary)
    parents = {
        c: p for p, node in enumerate(gltf["nodes"]) for c in node.get("children", [])
    }
    chains = [_ancestry(joint, parents) for joint in skin["joints"]]
    vertices = []
    for t in range(len(times)):
        local = _matrices(translations[t], rotations[t])
        world = np.stack([functools.reduce(np.matmul, local[c]) for c in chains])
        blended = np.einsum("vi,vijk->vjk", weights, (world @ inverse_binds)[joints])
        vertices.append(
            np.einsum("vjk,vk->vj", blended[:, :3, :3], rest) + blended[:, :3, 3]
        )
    fps = (len(times) - 1) / times[-1] if len(times) > 1 else DEFAULT_FPS
    return np.stack(vertices), faces.astype(np.int64), float(fps)


def _node_tracks(
    gltf: dict[str, Any], binary: bytes
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keyframe times (T,), and every node's translation (T, N, 3) and rotation
    quaternion (T, N, 4) at each; nodes without a channel keep their rest values."""
    animation = gltf["animations"][0]
    times = _read_accessor(gltf, binary, animation["samplers"][0]["input"])[:, 0]
    num_frames, num_nodes = len(times), len(gltf["nodes"])
    translations = np.zeros((num_frames, num_nodes, 3))
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (num_frames, num_nodes, 1))
    for n, node in enumerate(gltf["nodes"]):
        translations[:, n] = node.get("translation", [0.0, 0.0, 0.0])
        rotations[:, n] = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    tracks = {"translation": translations, "rotation": rotations}
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        target = channel["target"]
        tracks[target["path"]][:, target["node"]] = _read_accessor(
            gltf, binary, sampler["output"]
        )
    return times, translations, rotations


def _ancestry(node: int, parents: dict[int, int]) -> list[int]:
    """``node`` and its ancestors, from the root down."""
    chain = [node]
    while chain[-1] in parents:
        chain.append(parents[chain[-1]])
    return chain[::-1]


def _matrices(translations: np.ndarray, quaternions_xyzw: np.ndarray) -> np.ndarray:
    """(N, 4, 4) rigid transforms of (N, 3) translations and (N, 4) quaternions."""
    x, y, z, w = np.moveaxis(quaternions_xyzw, -1, 0)
    matrices = np.tile(np.eye(4), (len(translations), 1, 1))
    matrices[:, :3, :3] = np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1
            ),
            np.stack(
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1
            ),
            np.stack(
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        axis=-2,
    )
    matrices[:, :3, 3] = translations
    return matrices


def _load_morph_glb(glb: bytes) -> tuple[np.ndarray, np.ndarray, float]:
    """Read back a GLB written by ``morph_glb`` (morph targets).

    Returns:
        vertices: (T, V, 3) positions at every frame (the mesh's own space).
        faces: (F, 3) triangles.
        fps: Playback rate.
    """
    gltf, binary = _unpack_glb(glb)
    primitive = gltf["meshes"][0]["primitives"][0]
    base = _read_accessor(gltf, binary, primitive["attributes"]["POSITION"])
    faces = _triangle_faces(gltf, binary, primitive)
    offsets = [
        _read_accessor(gltf, binary, t["POSITION"]) for t in primitive["targets"]
    ]
    times = gltf["accessors"][gltf["animations"][0]["samplers"][0]["input"]]
    fps = (times["count"] - 1) / times["max"][0] if times["count"] > 1 else DEFAULT_FPS
    return base[None] + np.stack(offsets), faces.astype(np.int64), float(fps)


# ----------------------------------------------------------------------
# Per-frame meshes
# ----------------------------------------------------------------------


def save_meshes(meshes: list[trimesh.Trimesh], output_dir: str) -> None:
    """Write one ``mesh_<frame>.glb`` per non-empty mesh into ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)
    for index, mesh in enumerate(meshes):
        if not mesh.is_empty:
            mesh.export(os.path.join(output_dir, f"mesh_{index:03d}.glb"))


# ----------------------------------------------------------------------
# GLB containers
# ----------------------------------------------------------------------


class _BinaryBuilder:
    """Builder of 4-byte-aligned buffer views and accessors, appended to a GLB
    buffer."""

    def __init__(
        self,
        binary: bytes,
        buffer_views: list[dict[str, Any]],
        accessors: list[dict[str, Any]],
    ):
        padded = binary + b"\x00" * (-len(binary) % 4)
        self.chunks = [padded]
        self.byte_length = len(padded)
        self.buffer_views = buffer_views
        self.accessors = accessors

    def add_view(self, array: np.ndarray, target: int | None = None) -> int:
        """Append the bytes of ``array`` as a buffer view; returns its index."""
        data = np.ascontiguousarray(array).tobytes()
        view: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": self.byte_length,
            "byteLength": len(data),
        }
        if target is not None:
            view["target"] = target
        self.buffer_views.append(view)
        padding = -len(data) % 4
        self.chunks.append(data + b"\x00" * padding)
        self.byte_length += len(data) + padding
        return len(self.buffer_views) - 1

    def add_accessor(
        self,
        view: int,
        array: np.ndarray,
        accessor_type: str,
        offset: int = 0,
        bounds: bool = False,
    ) -> int:
        """An accessor of ``array`` (its type and count), ``offset`` bytes into
        buffer view ``view``; returns its index."""
        accessor: dict[str, Any] = {
            "bufferView": view,
            "componentType": _COMPONENT_TYPES[array.dtype],
            "count": int(array.shape[0]),
            "type": accessor_type,
        }
        if offset:
            accessor["byteOffset"] = offset
        if bounds:
            accessor["min"] = np.atleast_1d(array.min(axis=0)).tolist()
            accessor["max"] = np.atleast_1d(array.max(axis=0)).tolist()
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def add(
        self,
        array: np.ndarray,
        accessor_type: str,
        target: int | None = None,
        bounds: bool = False,
    ) -> int:
        """``array`` in its own buffer view and accessor; returns the accessor."""
        view = self.add_view(array, target)
        return self.add_accessor(view, array, accessor_type, bounds=bounds)

    def binary(self) -> bytes:
        """The buffer: the original bytes, then every appended view."""
        return b"".join(self.chunks)


def _pack_glb(gltf: dict[str, Any], binary: bytes) -> bytes:
    """GLB bytes of a glTF JSON and its binary buffer."""
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    total_length = 12 + 8 + len(json_bytes) + 8 + len(binary)
    return b"".join(
        [
            struct.pack("<III", _GLB_MAGIC, _GLB_VERSION, total_length),
            struct.pack("<II", len(json_bytes), _JSON_CHUNK),
            json_bytes,
            struct.pack("<II", len(binary), _BIN_CHUNK),
            binary,
        ]
    )


def _unpack_glb(glb: bytes) -> tuple[dict[str, Any], bytes]:
    """The glTF JSON and binary buffer of GLB bytes."""
    magic, version, _ = struct.unpack_from("<III", glb, 0)
    if magic != _GLB_MAGIC or version != _GLB_VERSION:
        raise ValueError("not a glTF 2.0 binary (GLB) file")
    json_length, _ = struct.unpack_from("<II", glb, 12)
    gltf = json.loads(glb[20 : 20 + json_length])
    binary = b""
    if 20 + json_length < len(glb):
        bin_length, _ = struct.unpack_from("<II", glb, 20 + json_length)
        binary = glb[28 + json_length : 28 + json_length + bin_length]
    return gltf, binary


def _triangle_faces(
    gltf: dict[str, Any], binary: bytes, primitive: dict[str, Any]
) -> np.ndarray:
    """Read triangle indices, implicit in vertex order for non-indexed meshes."""
    if "indices" in primitive:
        return _read_accessor(gltf, binary, primitive["indices"]).reshape(-1, 3)
    if primitive.get("mode", 4) != 4:  # glTF TRIANGLES
        raise ValueError("only triangles are supported for non-indexed meshes")
    count = gltf["accessors"][primitive["attributes"]["POSITION"]]["count"]
    return np.arange(count).reshape(-1, 3)


def _read_accessor(gltf: dict[str, Any], binary: bytes, index: int) -> np.ndarray:
    """A tightly packed, non-sparse accessor as a (count, width) array."""
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(_DTYPES[accessor["componentType"]])
    width = _WIDTHS[accessor["type"]]
    if (
        "sparse" in accessor
        or view.get("byteStride", dtype.itemsize * width) != dtype.itemsize * width
    ):
        raise ValueError("sparse or interleaved accessors are not supported")
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.frombuffer(binary, dtype, accessor["count"] * width, offset).reshape(
        accessor["count"], width
    )
