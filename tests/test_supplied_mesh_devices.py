import numpy as np
import pytest
import torch
import trimesh

from actionmeshv2.nodes import fit_to_box
from actionmeshv2.pipeline import ActionMeshV2, validate_mps_workflow
from actionmeshv2.representations.base import Animation
from actionmeshv2.representations.mesh.representation import MeshConfig, MeshReference, MeshRepresentation


@pytest.fixture(params=["cpu", "mps", "cuda"])
def device(request):
    if request.param == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device(request.param)


def test_fit_to_box_keeps_float64_transform_on_cpu(device):
    points = torch.tensor([[0., 1., 2.], [2., 4., 5.], [-1., 3., 0.]])
    actual = fit_to_box(points.to(device), 1.0)
    torch.testing.assert_close(actual, fit_to_box(points, 1.0))
    assert actual.dtype == torch.float64
    assert actual.device.type == "cpu"


def test_animate_supplied_mesh_follows_motion(device, monkeypatch):
    mesh = trimesh.Trimesh(
        vertices=[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        faces=[[0, 1, 2]],
        process=False,
    )
    points = torch.tensor(mesh.vertices, dtype=torch.float32, device=device)
    reference = MeshReference(
        points=points,
        asset_indices=np.arange(len(mesh.vertices)),
        model_from_asset=torch.eye(4, dtype=torch.float64),
        mesh=mesh,
        welded=None,
        source_glb=None,
    )
    nodes = torch.tensor([0], device=device)
    positions = torch.tensor([[[0., 0., 0.]], [[0.25, -0.4, 0.15]]], device=device)
    rotations = torch.eye(3, device=device).expand(2, 1, 3, 3)
    animation = Animation(
        node_positions=positions.cpu().numpy(),
        node_rotations=rotations.cpu().numpy(),
        node_indices=nodes.cpu().numpy(),
        identity=torch.empty(0),
    )
    representation = MeshRepresentation.__new__(MeshRepresentation)
    representation.device = device
    representation.config = MeshConfig()
    solve = representation.config.deformation.solve
    solved_devices = []

    def record_solve(vertices, edges, node_indices, positions, rotations):
        solved_devices.append(positions.device.type)
        return solve(vertices, edges, node_indices, positions, rotations)

    monkeypatch.setattr(representation.config.deformation, "solve", record_solve)
    result = representation.animate(reference, nodes, positions, rotations, animation)
    assert solved_devices == ["cpu" if device.type == "mps" else device.type]
    assert np.isfinite(result.vertices).all()
    np.testing.assert_allclose(result.vertices[0], mesh.vertices, atol=1e-6)
    np.testing.assert_allclose(result.vertices[:, 0], animation.node_positions[:, 0], atol=1e-6)


def test_mps_requires_supplied_mesh_before_loading_weights():
    with pytest.raises(ValueError, match="supplied mesh"):
        ActionMeshV2.from_pretrained(device="mps", representation="gaussians")
    with pytest.raises(ValueError, match="supplied mesh"):
        validate_mps_workflow("mps", "mesh", extracts_mesh=True)
    validate_mps_workflow("mps", "mesh")
    validate_mps_workflow("cuda", "gaussians", extracts_mesh=True)
