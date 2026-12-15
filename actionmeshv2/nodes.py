# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deformation nodes: the pose of an asset.

The pose is K=128 nodes on the surface of the asset, each with a position
``p_k`` and a rotation ``R_k`` relative to the reference pose (so the reference
nodes ``A*`` have identity rotations). Networks take them packed as 9 channels:
the position and the 6D representation of the rotation.

Tensors: positions (..., K, 3), rotations (..., K, 3, 3), packed (..., K, 9).

Also the geometry helpers shared by the pipeline (farthest point sampling,
similarity transforms).
"""

import math

import torch
import torch.nn.functional as F


def pack_nodes(positions: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    """(..., K, 3) positions and (..., K, 3, 3) rotations -> (..., K, 9).

    The 6D representation of a rotation is its first two rows (Zhou et al. 2019).
    """
    rotations_6d = rotations.to(positions)[..., :2, :].flatten(-2)
    return torch.cat([positions, rotations_6d], dim=-1)


def unpack_nodes(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., K, 9) -> (..., K, 3) positions and (..., K, 3, 3) rotations.

    The rotation is rebuilt from its two first rows by Gram-Schmidt.
    """
    row1, row2 = packed[..., 3:6], packed[..., 6:9]
    b1 = F.normalize(row1, dim=-1)
    b2 = F.normalize(row2 - (b1 * row2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return packed[..., :3], torch.stack([b1, b2, b3], dim=-2)


def farthest_point_sampling(points: torch.Tensor, num_samples: int) -> torch.Tensor:
    """(B, S) indices of the S = ``num_samples`` farthest point samples of (B, N, 3)
    points.

    Starts from the first point; each next sample is the point farthest from all
    the previous ones (the first one on ties).
    """
    B, N, _ = points.shape
    batch = torch.arange(B, device=points.device)
    indices = torch.zeros(B, num_samples, dtype=torch.long, device=points.device)
    sq_distances = torch.full((B, N), float("inf"), device=points.device)
    for i in range(1, num_samples):
        offsets = points - points[batch, indices[:, i - 1]][:, None]
        sq_distances = torch.minimum(sq_distances, (offsets * offsets).sum(-1))
        indices[:, i] = sq_distances.argmax(dim=1)
    return indices


def select_nodes(
    points: torch.Tensor, num_nodes: int, max_candidates: int, seed: int
) -> torch.Tensor:
    """(K,) indices of the reference nodes among (N, 3) ``points``: K = ``num_nodes``
    farthest point samples, among a random subset of ``max_candidates`` points when
    there are more."""
    candidates = torch.arange(points.shape[0], device=points.device)
    if points.shape[0] > max_candidates:
        generator = torch.Generator().manual_seed(seed)
        subset = torch.randperm(points.shape[0], generator=generator)[:max_candidates]
        candidates = candidates[subset.to(points.device)]
    indices = farthest_point_sampling(points[candidates][None], num_nodes)
    return candidates[indices[0]]


def smooth_positions(positions: torch.Tensor, smoothing: float) -> torch.Tensor:
    """(T, K, 3) node positions smoothed over time by a Gaussian kernel of sigma =
    sqrt(2 * ``smoothing``) frames (0: off). Frame 0, the reference, is kept as is;
    rotations are not smoothed."""
    num_frames = positions.shape[0]
    if smoothing == 0 or num_frames < 2:
        return positions.clone()
    sigma = math.sqrt(2.0 * smoothing)
    radius = min(math.ceil(3.0 * sigma), num_frames - 1)
    offsets = torch.arange(
        -radius, radius + 1, device=positions.device, dtype=torch.float32
    )
    kernel = torch.exp(-offsets.square() / (2.0 * sigma * sigma))
    kernel = (kernel / kernel.sum()).reshape(1, 1, -1)

    signals = positions.float().permute(1, 2, 0).reshape(-1, 1, num_frames)
    signals = F.pad(signals, (radius, radius), mode="replicate")
    smoothed = F.conv1d(signals, kernel).reshape(*positions.shape[1:], num_frames)
    smoothed = smoothed.permute(2, 0, 1).to(positions.dtype)
    smoothed[0] = positions[0]
    return smoothed


def fill_box(points: torch.Tensor, extent: float) -> tuple[torch.Tensor, float]:
    """Center and scale mapping (N, 3) points into the [-extent, extent] box,
    their longest side spanning it: ``x -> (x - center) * scale``."""
    lo, hi = points.amin(dim=0), points.amax(dim=0)
    center = (lo + hi) / 2
    scale = extent / ((hi - lo + 1e-6) / 2).amax()
    return center, float(scale)


def similarity_matrix(center: torch.Tensor, scale: float) -> torch.Tensor:
    """(4, 4) float64 matrix of ``x -> (x - center) * scale``."""
    matrix = torch.eye(4, dtype=torch.float64)
    matrix[:3, :3] *= scale
    matrix[:3, 3] = -scale * center.detach().double().cpu()
    return matrix


def transform_points(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """(..., 3) points transformed by a (4, 4) affine matrix."""
    matrix = matrix.to(points)
    return points @ matrix[:3, :3].T + matrix[:3, 3]
