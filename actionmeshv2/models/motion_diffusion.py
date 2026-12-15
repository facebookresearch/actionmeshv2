# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Motion diffusion model: generates the node sequence of an animation.

Each node of each frame is one token. A token is the (normalized) node, concatenated
with the reference node of the same index, which identifies the surface point it
follows. The flow step of each frame is an extra token of that frame. Tokens of all
frames attend to each other (rotary embeddings of the frame index), attend to the
video features of their frame, and attend to the identity of the asset, which is
never generated. One model serves both representations: the identity of each one
is first mapped into a shared space by its own linear map.
"""

import torch
import torch.nn as nn
from actionmeshv2.models.layers import (
    DiTBlock,
    PretrainedModel,
    rope_frequencies,
    SinusoidalEmbedding,
)
from diffusers.models.embeddings import TimestepEmbedding, Timesteps

# The model sees node positions divided by POSITION_SCALE: its training sequences
# were scaled into the [-0.99, 0.99] box.
POSITION_SCALE = 0.99


class MotionDiffusionModel(PretrainedModel):
    """Flow velocity of a node sequence (``num_layers`` DiT blocks, U-Net-like
    skips), given the video features, the identity and the reference nodes.

    Args:
        node_dim: Channels of a packed node (position and 6D rotation, ``pack_nodes``).
        num_layers: Number of DiT blocks.
        width: Token width.
        num_heads: Attention heads.
        mlp_ratio: Feed-forward width, as a multiple of ``width``.
        video_dim: Channels of the video features (DINOv2).
        identity_dim: Channels of the identity tokens.
        representations: Representations of the assets, each with its identity map.
    """

    def __init__(
        self,
        node_dim: int = 9,
        num_layers: int = 21,
        width: int = 2048,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        video_dim: int = 1024,
        identity_dim: int = 64,
        representations: tuple[str, ...] = ("mesh", "gaussians"),
    ):
        super().__init__()
        self.num_layers = num_layers
        self.head_dim = width // num_heads

        self.flow_step_proj = Timesteps(
            width, flip_sin_to_cos=False, downscale_freq_shift=0
        )
        self.flow_step_embedder = TimestepEmbedding(
            width, 4 * width, act_fn="gelu", out_dim=width
        )
        self.node_proj_in = nn.Linear(2 * node_dim, width)
        self.node_index_embedder = SinusoidalEmbedding(width)
        self.identity_maps = nn.ModuleDict(
            {
                name: nn.Linear(identity_dim, identity_dim, bias=False)
                for name in representations
            }
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    width,
                    num_heads,
                    video_dim=video_dim,
                    identity_dim=identity_dim,
                    mlp_ratio=mlp_ratio,
                    skip=layer > num_layers // 2,
                )
                for layer in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(width)
        self.node_proj_out = nn.Linear(width, node_dim)

    def forward(
        self,
        nodes: torch.Tensor,
        flow_step: torch.Tensor,
        frame_index: torch.Tensor,
        video_features: torch.Tensor,
        identity: torch.Tensor,
        nodes_ref: torch.Tensor,
        representation: str,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Flow velocity of a (normalized, packed) node sequence.

        Args:
            nodes: (B, T, K, 9) noisy nodes, positions divided by ``POSITION_SCALE``;
                noise-free frames have flow step 0.
            flow_step: (B, T) flow step of each frame, in [0, 1000].
            frame_index: (B, T) frame index of each frame in the video.
            video_features: (B, T, S, video_dim) video features of each frame.
            identity: (B, L, identity_dim) identity of the asset.
            nodes_ref: (B, K, 9) reference nodes, in the same units.
            representation: "mesh" (or "gaussians") of the identity.
            dtype: Autocast dtype of the blocks' attentions (None: float32). The
                embeddings, the residual stream, the skips, the feed-forwards and the
                velocity head stay float32 (bfloat16 there makes the nodes jitter).

        Returns:
            (B, T, K, 9) velocity.
        """
        B, T, K, _ = nodes.shape
        identity = self.identity_maps[representation](identity)

        # Node tokens, each with its reference node: (B*T, K, width).
        x = torch.cat([nodes, nodes_ref[:, None].expand(-1, T, -1, -1)], dim=-1)
        x = self.node_proj_in(x.flatten(0, 1))
        x = x + self.node_index_embedder(
            torch.arange(K, device=x.device, dtype=torch.float32)
        )

        # The flow step of each frame, prepended as an extra token.
        flow_token = self.flow_step_embedder(
            self.flow_step_proj(flow_step.flatten()).to(x.dtype)
        )
        x = torch.cat([flow_token[:, None], x], dim=1)

        # Rotary embedding of the frame index, shared by the tokens of a frame.
        positions = (
            frame_index - frame_index.min(dim=1, keepdim=True).values
        ).flatten()
        cos, sin = rope_frequencies(positions, self.head_dim)
        rope = (cos[:, None].expand(-1, K + 1, -1), sin[:, None].expand(-1, K + 1, -1))

        # U-Net-like skips: the first half of the blocks feeds the second half.
        video = video_features.flatten(0, 1)
        half, skips = self.num_layers // 2, []
        for layer, block in enumerate(self.blocks):
            skip = skips.pop() if layer > half else None
            x = block(x, video, identity, rope, num_frames=T, skip=skip, dtype=dtype)
            if layer < half:
                skips.append(x)

        # Velocity of the node tokens (the flow token is dropped).
        x = self.node_proj_out(self.norm_out(x)[:, -K:])
        return x.reshape(B, T, K, -1)
