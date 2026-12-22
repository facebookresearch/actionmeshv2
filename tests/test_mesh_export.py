import numpy as np
import pytest
import torch
import trimesh

from actionmeshv2.representations.mesh import export
from actionmeshv2.representations.mesh.deformation import Skinning


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("animation", ["morph", "skinned"])
def test_triangle_round_trip(indexed, animation):
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0],
         [2, 0, 0], [3, 0, 0], [2, 1, 0]], dtype=np.float32
    )
    faces = np.array([[1, 2, 0], [4, 5, 3]])
    mesh = trimesh.Trimesh(vertices, faces, process=False)

    def omit_indices(tree):
        del tree["meshes"][0]["primitives"][0]["indices"]

    source = mesh.export(
        file_type="glb",
        include_normals=True,
        tree_postprocessor=None if indexed else omit_indices,
    )
    if not indexed:
        faces = np.array([[0, 1, 2], [3, 4, 5]])

    export.check_glb(source)
    translation = torch.tensor([[[0., 0., 0.]], [[0., 0., 1.]]])
    expected = vertices[None] + translation.numpy()
    if animation == "morph":
        result = export.morph_glb(source, expected, fps=24)
    else:
        skin = Skinning(
            indices=torch.zeros((6, 1), dtype=torch.long),
            weights=torch.ones((6, 1)),
            rest_positions=torch.zeros((1, 3)),
            positions=translation,
            rotations=torch.eye(3).expand(2, 1, 3, 3),
        )
        result = export.skin_glb(source, skin, fps=24)

    actual, triangles, fps = export.load_animated_glb(result)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(triangles, faces)
    assert fps == pytest.approx(24)
