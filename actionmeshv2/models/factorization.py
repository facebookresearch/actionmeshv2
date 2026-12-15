# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shape factorization into identity and pose: the decoupler and the coupler.

A posed asset is a VecSet latent ``Z`` (L tokens) together with its K deformation
nodes ``A`` (the pose). The decoupler removes the pose from the latent, giving a
pose-invariant identity ``Id = D(Z, A)``; the coupler puts any pose back,
``Z' = C(Id, A')``. Both share one architecture: the latent (or identity) tokens
and the node tokens are refined separately, then attend jointly, and the latent
(or identity) slots are read out.

The identity of a reference asset is the decoupler output averaged over P randomly
rotated, scaled and translated copies of the asset (``rigid_copies``; see
``Representation.extract_identity``).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from actionmeshv2.models.layers import (
    FrequencyEmbedding,
    PretrainedModel,
    SinusoidalEmbedding,
    TransformerBlock,
)


class _TwoStreamTransformer(PretrainedModel):
    """Tokens and nodes refined separately (``stream_depth`` blocks each), then
    jointly (``depth`` blocks); the token slots are projected to ``out_dim``."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        node_dim: int = 9,
        node_num_freqs: int = 8,
        hidden_dim: int = 2048,
        depth: int = 6,
        stream_depth: int = 2,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()

        def blocks(n: int) -> nn.ModuleList:
            return nn.ModuleList(
                [TransformerBlock(hidden_dim, num_heads, mlp_ratio) for _ in range(n)]
            )

        self.token_proj_in = nn.Linear(in_dim, hidden_dim)
        self.token_blocks = blocks(stream_depth)

        # Node positions are frequency-embedded; their 6D rotation is appended raw.
        self.node_embedder = FrequencyEmbedding(node_num_freqs)
        self.node_proj_in = nn.Linear(
            self.node_embedder.out_dim + node_dim - 3, hidden_dim
        )
        self.node_index_embedder = SinusoidalEmbedding(hidden_dim)
        self.node_blocks = blocks(stream_depth)

        self.joint_blocks = blocks(depth)
        self.norm_out = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.proj_out = nn.Linear(hidden_dim, out_dim)

    def embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, L, in_dim) latent or identity tokens -> (B, L, hidden_dim)."""
        h = self.token_proj_in(tokens)
        for block in self.token_blocks:
            h = block(h)
        return h

    def embed_nodes(self, nodes: torch.Tensor) -> torch.Tensor:
        """(B, K, 9) packed nodes -> (B, K, hidden_dim) node tokens."""
        # In float32: bf16 is too coarse for the high-frequency sines.
        with torch.autocast(nodes.device.type, enabled=False):
            position_embedding = self.node_embedder(nodes[..., :3])
        h = self.node_proj_in(torch.cat([position_embedding, nodes[..., 3:]], dim=-1))
        index = torch.arange(h.shape[1], device=h.device, dtype=torch.float32)
        h = h + self.node_index_embedder(index)
        for block in self.node_blocks:
            h = block(h)
        return h

    def joint(self, h_tokens: torch.Tensor, h_nodes: torch.Tensor) -> torch.Tensor:
        """Joint self-attention over [nodes, tokens]; returns the token slots."""
        x = torch.cat([h_nodes, h_tokens], dim=1)
        for block in self.joint_blocks:
            x = block(x)
        return self.proj_out(self.norm_out(x[:, -h_tokens.shape[1] :]))


class Decoupler(_TwoStreamTransformer):
    """Identity from a latent and its nodes: ``Id = D(Z, A)``."""

    def __init__(self, latent_dim: int = 64, identity_dim: int = 64, **kwargs):
        super().__init__(in_dim=latent_dim, out_dim=identity_dim, **kwargs)
        self.identity_dim = identity_dim

    def forward(self, latent: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            latent: (B, L, latent_dim) VecSet latents.
            nodes: (B, K, 9) packed nodes of each latent (``pack_nodes``).

        Returns:
            (B, L, identity_dim) identity tokens, before averaging over rigid
            copies and normalization (see ``Representation.extract_identity``).
        """
        return self.joint(self.embed_tokens(latent), self.embed_nodes(nodes))

    def normalize(self, identity: torch.Tensor) -> torch.Tensor:
        """Layer-normalize each identity token (no affine parameters)."""
        return F.layer_norm(identity, (self.identity_dim,))


class Coupler(_TwoStreamTransformer):
    """Latent of the asset in a new pose: ``Z' = C(Id, A')``."""

    def __init__(self, identity_dim: int = 64, latent_dim: int = 64, **kwargs):
        super().__init__(in_dim=identity_dim, out_dim=latent_dim, **kwargs)

    def forward(self, identity: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            identity: (B, L, identity_dim) identity tokens.
            nodes: (B, T, K, 9) packed nodes of T poses.

        Returns:
            (B, T, L, latent_dim) latent of the asset in each pose.
        """
        B, T = nodes.shape[:2]
        # The identity is refined once and shared by the T poses.
        h_identity = self.embed_tokens(identity).repeat_interleave(T, dim=0)
        h_nodes = self.embed_nodes(nodes.flatten(0, 1))
        latent = self.joint(h_identity, h_nodes)
        return latent.reshape(B, T, *latent.shape[1:])


# ----------------------------------------------------------------------
# Rigid copies of a reference asset, for its identity
# ----------------------------------------------------------------------


def _rescale(xyz: torch.Tensor, extent: float, mode: str) -> torch.Tensor:
    """Each copy of (1, P, N, 3) points rescaled into the [-extent, extent] box.

    "fill": recentered, its longest side scaled to the whole box.
    "fit": only shrunk (around the origin) where it does not fit in the box.
    """
    lo, hi = xyz.amin(dim=2, keepdim=True), xyz.amax(dim=2, keepdim=True)
    if mode == "fill":
        center = (lo + hi) / 2
        scale = extent / ((hi - lo + 1e-6) / 2).amax(dim=-1, keepdim=True)
    else:
        center = torch.zeros_like(lo)
        max_abs = torch.maximum(lo.abs(), hi.abs()).amax(dim=-1, keepdim=True)
        scale = (extent / max_abs.clamp(min=1e-6)).clamp(max=1.0)
    return (xyz - center) * scale


def _max_translation(
    xyz: torch.Tensor, direction: torch.Tensor, extent: float
) -> torch.Tensor:
    """(1, P, 1) largest move along each (1, P, 3) unit direction keeping (1, P, N, 3)
    points inside the [-extent, extent] box."""
    xyz_max, xyz_min = xyz.max(dim=2)[0], xyz.min(dim=2)[0]
    limit = torch.where(
        direction > 0,
        (extent - xyz_max) / direction.clamp(min=1e-8),
        (-extent - xyz_min) / direction.clamp(max=-1e-8),
    )
    return limit.min(dim=2)[0].unsqueeze(-1).clamp(min=0)


def _axis_rotation(axis: str, degrees: torch.Tensor) -> torch.Tensor:
    """(P, 3, 3) rotations by (P,) ``degrees`` about the "X", "Y" or "Z" axis."""
    angle = degrees / 180.0 * math.pi
    cos, sin, one, zero = (
        angle.cos(),
        angle.sin(),
        torch.ones_like(angle),
        torch.zeros_like(angle),
    )
    rows = {
        "X": (one, zero, zero, zero, cos, -sin, zero, sin, cos),
        "Y": (cos, zero, sin, zero, one, zero, -sin, zero, cos),
        "Z": (cos, -sin, zero, sin, cos, zero, zero, zero, one),
    }[axis]
    return torch.stack(rows, dim=-1).reshape(*angle.shape, 3, 3)


def rigid_copies(
    surface: torch.Tensor,
    node_positions: torch.Tensor,
    num_copies: int,
    copy_scale_range: tuple[float, float],
    seed: int,
    extent: float = 0.99,
    max_angles: tuple[float, float, float] = (180.0, 30.0, 30.0),
    scale_range: tuple[float, float] = (0.6, 1.0),
    max_translation: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """P copies of a Y-up asset under random rigid motions; copy 0 is the asset itself.

    Each other copy is rotated (yaw about Y, then pitch, then roll, uniform within
    ``max_angles`` degrees) and refilled into the box; then all copies are scaled
    by one factor drawn in ``scale_range``, each copy by its own factor drawn in
    ``copy_scale_range`` (staying in the box), and each is translated by at most
    ``max_translation`` while staying in the box. The random draws restart from
    ``seed`` at every step, as in training.

    Args:
        surface: (N, C) surface points, normals, then any features (unchanged).
        node_positions: (K, 3) node positions of the asset.
        num_copies: P.
        copy_scale_range: Range of the per-copy scale ((1, 1): off).
        seed: Seed of the random motions.

    Returns:
        surfaces: (P, N, C) the copies' surfaces.
        positions: (P, K, 3) the copies' node positions.
        rotations: (P, 3, 3) the copies' rotations (identity for copy 0).
    """
    device, num_points = surface.device, surface.shape[0]
    generator = torch.Generator()

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=generator.manual_seed(seed)).to(device)

    xyz = torch.cat([surface[:, :3], node_positions])[None, None].repeat(
        1, num_copies, 1, 1
    )
    normals = surface[None, :, 3:6].repeat(num_copies, 1, 1)
    xyz_0, normals_0 = xyz[:, :1].clone(), normals[:1].clone()

    # Rotations (yaw, then pitch, then roll), then refill each copy into the box.
    angles = rand(1, num_copies, 3) * 2 - 1
    rotations = torch.eye(3, device=device).repeat(num_copies, 1, 1)
    for i, (axis, max_angle) in enumerate(zip("YXZ", max_angles)):
        rotations = _axis_rotation(axis, angles[0, :, i] * max_angle) @ rotations
    xyz = xyz @ rotations.transpose(-1, -2)[None]
    normals = normals @ rotations.transpose(-1, -2)
    xyz = _rescale(xyz, extent, mode="fill")

    # One scale shared by all copies.
    scale = rand(1, 1, 1, 1) * (scale_range[1] - scale_range[0]) + scale_range[0]
    xyz = xyz * scale.clamp(max=1.0)

    # A scale per copy, at most the one that keeps it in the box.
    if copy_scale_range != (1.0, 1.0):
        low, high = copy_scale_range
        copy_scale = rand(1, num_copies, 1) * (high - low) + low
        max_scale = extent / xyz.abs().amax(dim=(2, 3))[..., None].clamp(min=1e-6)
        xyz = xyz * copy_scale.clamp(max=max_scale)[:, :, None]

    # A translation per copy, within the room left in the box.
    randoms = rand(1, num_copies, 4)
    direction = randoms[:, :, :3] * 2 - 1
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    radius = torch.minimum(
        randoms[:, :, 3:] * max_translation, _max_translation(xyz, direction, extent)
    )
    xyz = xyz + direction[:, :, None] * radius[:, :, None]

    # Copy 0 is the asset itself (only kept inside the box).
    xyz = torch.cat(
        [_rescale(xyz_0, extent, "fit"), _rescale(xyz, extent, "fit")[:, 1:]], dim=1
    )
    normals = torch.cat([normals_0, normals[1:]])
    rotations = torch.cat([torch.eye(3, device=device)[None], rotations[1:]])

    features = surface[None, :, 6:].expand(num_copies, -1, -1)
    surfaces = torch.cat([xyz[0, :, :num_points], normals, features], dim=-1)
    return surfaces, xyz[0, :, num_points:], rotations
