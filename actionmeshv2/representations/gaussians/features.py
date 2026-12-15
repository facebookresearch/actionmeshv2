# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Image features lifted onto 3D Gaussians: the input of TripoSplat's VAE encoder.

TripoSplat's VAE encodes points carrying DINOv3 and FLUX.2 VAE image features, as its
training data had them, from renders of each asset. The same is done on Gaussians:

1. Render views around the asset (Hammersley directions at distance 2, 40-degree
   field of view, 512 px), the asset centred and its longest side scaled to 1,
   composited on black and quantized to 8 bits.
2. Encode them with DINOv3 (upscaled to 1024 px, Pillow's Lanczos) and the FLUX.2 VAE
   (512 px, a posterior sample).
3. At each point, average over all the views the features bilinearly sampled at its
   projection (no visibility test).
"""

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from actionmeshv2.representations.gaussians.gaussians import Gaussians, rasterize
from PIL import Image

CAMERA_DISTANCE = 2.0
CAMERA_SEED = 42  # random offset of the Hammersley sequence, as in the training data
FOV = 40.0  # degrees
RENDER_SIZE = 512
DINO_SIZE = 1024
GRID_SIZE = 64  # feature grid of a view, for both encoders
DINO_CHANNELS = 1280
FLUX_CHANNELS = 32
VIEWS_PER_BATCH = 4  # also fixes the order of the FLUX.2 posterior noise
POINTS_PER_BATCH = 10_000
# The FLUX.2 VAE's batch-norm epsilon, as in the training data's features (TripoSplat's
# encoder module uses 1e-5).
FLUX_BATCH_NORM_EPS = 1e-4


@torch.no_grad()
def featurize(
    gaussians: Gaussians,
    candidates: torch.Tensor,
    num_points: int,
    num_views: int,
    seed: int,
    dinov3: Any,
    flux2_encoder: Any,
    model_to_cameras: torch.Tensor,
) -> torch.Tensor:
    """(N, 6 + 1280 + 32) points sampled among the Gaussians' centers, with radial
    normals, DINOv3 and FLUX.2 features (see the module docstring).

    Args:
        gaussians: The Gaussians.
        candidates: (M, 3) centers the N = ``num_points`` points are drawn from
            (without replacement if M >= N); they also give the render framing.
        num_points: N.
        num_views: Views rendered and averaged.
        seed: Seed of the point sampling and of the FLUX.2 posterior noise.
        dinov3: TripoSplat's DINOv3 (``DinoV3ViT``).
        flux2_encoder: TripoSplat's FLUX.2 VAE encoder (``Flux2VAEEncoder``).
        model_to_cameras: (3, 3) rotation from the Gaussians' frame to the cameras'
            (Z-up) frame.
    """
    device = candidates.device
    point_generator = torch.Generator().manual_seed(seed)
    # On the CPU: the same seed gives the same noise on any device.
    flux_generator = torch.Generator().manual_seed(seed + 1)
    points = _sample(candidates, num_points, point_generator)

    # Render framing: the candidates' box centred, its longest side 1.
    lower, upper = candidates.amin(dim=0), candidates.amax(dim=0)
    offset, scale = -(lower + upper) / 2, 1.0 / float((upper - lower).max())
    framed = Gaussians(
        (gaussians.positions.float() + offset) * scale,
        gaussians.rotations.float(),
        gaussians.scales.float() * scale,
        gaussians.opacities.float(),
        gaussians.colors.float(),
    )
    framed_points = (points + offset) * scale
    extrinsics, intrinsics = _cameras(num_views, device)
    extrinsics[:, :3, :3] = extrinsics[:, :3, :3] @ model_to_cameras.to(device)

    dino_sum = torch.zeros(num_points, DINO_CHANNELS, device=device)
    flux_sum = torch.zeros(num_points, FLUX_CHANNELS, device=device)
    for start in range(0, num_views, VIEWS_PER_BATCH):
        cameras = extrinsics[start : start + VIEWS_PER_BATCH]
        lenses = intrinsics[start : start + VIEWS_PER_BATCH]
        rgb = _render(framed, cameras, lenses)
        dino_sum += _lift(framed_points, _dino_grid(rgb, dinov3), cameras, lenses)
        flux = _flux_grid(rgb, flux2_encoder, flux_generator)
        flux_sum += _lift(framed_points, flux, cameras, lenses)
    normals = F.normalize(points, dim=-1)
    return torch.cat(
        [points, normals, dino_sum / num_views, flux_sum / num_views], dim=1
    )


def _sample(
    candidates: torch.Tensor, num_points: int, generator: torch.Generator
) -> torch.Tensor:
    """(num_points, 3) candidates drawn without replacement (with, if too few)."""
    if candidates.shape[0] >= num_points:
        indices = torch.randperm(candidates.shape[0], generator=generator)[:num_points]
    else:
        indices = torch.randint(candidates.shape[0], (num_points,), generator=generator)
    return candidates[indices.to(candidates.device)]


# ----------------------------------------------------------------------
# Cameras and renders
# ----------------------------------------------------------------------


def _cameras(num_views: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(V, 4, 4) OpenCV world-to-camera matrices and (V, 3, 3) intrinsics mapping to
    [0, 1] image coordinates, of the training data's views in a Z-up frame: biased
    Hammersley directions (a quarter below the horizon), each camera aimed at the
    origin with its image's x axis horizontal."""
    offset = np.random.default_rng(CAMERA_SEED).random(2)
    extrinsics = torch.eye(4).repeat(num_views, 1, 1)
    for index in range(num_views):
        u = (index + offset[0]) / num_views
        u = 2 * u if u < 0.25 else 2 / 3 * u + 1 / 3
        yaw = (_radical_inverse(index) + offset[1]) * 2 * math.pi
        pitch = math.acos(1 - 2 * u) - math.pi / 2
        location = CAMERA_DISTANCE * np.array(
            [
                math.cos(yaw) * math.cos(pitch),
                math.sin(yaw) * math.cos(pitch),
                math.sin(pitch),
            ]
        )
        # Blender's camera axes: looking along -z, y up.
        z_axis = location / np.linalg.norm(location)
        x_axis = np.cross([0.0, 0.0, 1.0], z_axis)
        x_axis /= np.linalg.norm(x_axis)
        rotation = np.stack([x_axis, np.cross(z_axis, x_axis), z_axis])
        extrinsics[index, :3, :3] = torch.as_tensor(rotation, dtype=torch.float32)
        extrinsics[index, :3, 3] = torch.as_tensor(
            -rotation @ location, dtype=torch.float32
        )
    extrinsics[:, 1:3] *= -1  # OpenCV's camera axes: looking along +z, y down
    focal = 1.0 / math.tan(math.radians(FOV) / 2.0)
    intrinsics = torch.tensor(
        [[focal / 2, 0.0, 0.5], [0.0, focal / 2, 0.5], [0.0, 0.0, 1.0]]
    )
    return extrinsics.to(device), intrinsics.repeat(num_views, 1, 1).to(device)


def _radical_inverse(index: int) -> float:
    """The binary digits of ``index`` mirrored after the point (van der Corput)."""
    value, weight = 0.0, 0.5
    while index:
        value += (index % 2) * weight
        index //= 2
        weight *= 0.5
    return value


def _render(
    gaussians: Gaussians, extrinsics: torch.Tensor, intrinsics: torch.Tensor
) -> torch.Tensor:
    """(V, 3, 512, 512) uint8 views on black."""
    pixel_intrinsics = intrinsics.clone()
    pixel_intrinsics[:, :2] *= RENDER_SIZE
    colors, alphas = rasterize(gaussians, extrinsics, pixel_intrinsics, RENDER_SIZE)
    # Straight colors clamped to [0, 1], premultiplied.
    rgb = torch.minimum(colors[..., :3].clamp_min(0), alphas.clamp(0, 1))
    return (rgb * 255).round().to(torch.uint8).permute(0, 3, 1, 2).contiguous()


# ----------------------------------------------------------------------
# Image features
# ----------------------------------------------------------------------


def _dino_grid(rgb: torch.Tensor, dinov3: Any) -> torch.Tensor:
    """(V, 1280, 64, 64) DINOv3 patch features of (V, 3, H, W) uint8 views."""
    upscaled = [
        np.asarray(Image.fromarray(view).resize((DINO_SIZE, DINO_SIZE), Image.LANCZOS))
        for view in rgb.permute(0, 2, 3, 1).cpu().numpy()
    ]
    images = torch.from_numpy(np.stack(upscaled)).to(rgb.device).permute(0, 3, 1, 2)
    images = images.float() / 255
    mean = torch.tensor([0.485, 0.456, 0.406], device=rgb.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=rgb.device).view(1, 3, 1, 1)
    with torch.autocast(rgb.device.type, dtype=torch.bfloat16):
        tokens = dinov3((images - mean) / std).float()
    patches = tokens[:, 5:].transpose(1, 2)  # without the class and 4 register tokens
    return patches.reshape(-1, DINO_CHANNELS, GRID_SIZE, GRID_SIZE)


def _flux_grid(
    rgb: torch.Tensor, flux2_encoder: Any, generator: torch.Generator
) -> torch.Tensor:
    """(V, 32, 64, 64) FLUX.2 VAE latents (a posterior sample, normalized by the VAE's
    statistics) of (V, 3, 512, 512) uint8 views."""
    images = (rgb.float() / 255).to(torch.bfloat16) * 2 - 1
    moments = flux2_encoder.quant_conv(flux2_encoder.encoder(images))
    mean, logvar = moments.chunk(2, dim=1)
    std = torch.exp(0.5 * logvar.clamp(-30.0, 20.0))
    noise = torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
    latents = mean + std * noise.to(mean.device)
    # Normalized in 2x2 patches, as the statistics are.
    B, C, H, W = latents.shape
    packed = latents.reshape(B, C, H // 2, 2, W // 2, 2).permute(0, 1, 3, 5, 2, 4)
    packed = packed.reshape(B, C * 4, H // 2, W // 2)
    bn = flux2_encoder.bn
    bn_mean = bn.running_mean.view(1, -1, 1, 1).to(packed)
    bn_std = (bn.running_var + FLUX_BATCH_NORM_EPS).sqrt().view(1, -1, 1, 1).to(packed)
    normalized = ((packed - bn_mean) / bn_std).float()
    unpacked = normalized.reshape(B, C, 2, 2, H // 2, W // 2).permute(0, 1, 4, 2, 5, 3)
    return unpacked.reshape(B, C, H, W)


def _lift(
    points: torch.Tensor,
    grids: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
) -> torch.Tensor:
    """(N, C) sums over V views of their (V, C, h, w) feature ``grids`` bilinearly
    sampled at the projections of (N, 3) points (zero outside the image)."""
    total = torch.empty(points.shape[0], grids.shape[1], device=grids.device)
    for start in range(0, points.shape[0], POINTS_PER_BATCH):
        batch = points[start : start + POINTS_PER_BATCH]
        homogeneous = torch.cat([batch, torch.ones_like(batch[:, :1])], dim=-1)
        camera = (homogeneous @ extrinsics.transpose(-1, -2))[..., :3]
        projected = camera @ intrinsics.transpose(-1, -2)
        uv = projected[..., :2] / projected[..., 2:]
        sampled = F.grid_sample(
            grids, (uv * 2 - 1)[:, None], mode="bilinear", align_corners=False
        )
        per_view = sampled[:, :, 0].permute(0, 2, 1)  # (V, n, C)
        # Summed as the mean over the views times their count, as in training.
        total[start : start + POINTS_PER_BATCH] = grids.shape[0] * per_view.mean(dim=0)
    return total
