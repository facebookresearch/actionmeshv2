import numpy as np
import pytest

from actionmeshv2.representations.mesh import export


@pytest.mark.parametrize("hard_edge", [True, False])
def test_morph_normals_respect_source_seam(hard_edge):
    # Right-angle triangles with two duplicated vertices along the shared edge.
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 1]],
        dtype=np.float32,
    )
    if hard_edge:
        normals = np.repeat([[0, 0, 1], [0, 1, 0]], 3, axis=0)
    else:
        seam = [0, 2**-0.5, 2**-0.5]
        normals = [seam, seam, [0, 0, 1], seam, seam, [0, 1, 0]]
    normals = np.asarray(normals, dtype=np.float32)
    builder = export._BinaryBuilder(b"", [], [])
    primitive = {
        "attributes": {
            "POSITION": builder.add(vertices, "VEC3", 34962, bounds=True),
            "NORMAL": builder.add(normals, "VEC3", 34962),
        },
        "indices": builder.add(np.arange(6, dtype=np.uint16), "SCALAR", 34963),
    }
    gltf = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
        "buffers": [{"byteLength": builder.byte_length}],
        "bufferViews": builder.buffer_views,
        "accessors": builder.accessors,
    }
    source = export._pack_glb(gltf, builder.binary())
    # Translation keeps both hard and smooth normals fixed at rest and in motion.
    frames = np.stack([vertices, vertices + [2, 0, 0]])
    animated = export.morph_glb(source, frames)
    actual, faces, _ = export.load_animated_glb(animated)
    np.testing.assert_allclose(actual, frames)
    np.testing.assert_array_equal(faces, [[0, 1, 2], [3, 4, 5]])

    gltf, binary = export._unpack_glb(animated)
    for target in gltf["meshes"][0]["primitives"][0]["targets"]:
        delta = export._read_accessor(gltf, binary, target["NORMAL"])
        np.testing.assert_allclose(delta, 0, atol=1e-6)
