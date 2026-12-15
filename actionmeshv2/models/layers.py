# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Building blocks of the networks: their base class (``PretrainedModel``) and the
download of pretrained weights, embeddings, and the transformer blocks of the decoupler
and coupler (``TransformerBlock``) and of the motion diffusion model (``DiTBlock``)."""

import json
import math
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention import FeedForward
from diffusers.models.normalization import FP32LayerNorm, RMSNorm
from huggingface_hub import PyTorchModelHubMixin, snapshot_download
from safetensors import safe_open


# ----------------------------------------------------------------------
# Base class of the networks: saving and loading of their weights
# ----------------------------------------------------------------------

ModelT = TypeVar("ModelT", bound="PretrainedModel")


class PretrainedModel(nn.Module, PyTorchModelHubMixin):
    """A network saved as ``config.json`` (its constructor arguments) and
    ``model.safetensors`` (its weights), e.g. by ``save_pretrained``."""

    @classmethod
    def load(cls: type[ModelT], folder: str, device: str | torch.device) -> ModelT:
        """Load the network from ``folder`` onto ``device``.

        The network is built on ``device``, then its weights are read from the file
        and copied in one tensor at a time (no copy of the whole network in CPU
        memory). They are read on the CPU, which works on any device, including
        devices emulated before a GPU is attached (Hugging Face ZeroGPU).
        """
        with open(os.path.join(folder, "config.json")) as f:
            config = json.load(f)
        with torch.device(device):
            model = cls(**config)
        state = model.state_dict()
        path = os.path.join(folder, "model.safetensors")
        with safe_open(path, framework="pt", device="cpu") as weights:
            keys = set(weights.keys())
            if keys != set(state):
                raise KeyError(
                    f"{path} does not match {cls.__name__}: missing "
                    f"{sorted(set(state) - keys)[:5]}, unexpected {sorted(keys - set(state))[:5]}"
                )
            with torch.no_grad():
                for key in keys:
                    state[key].copy_(weights.get_tensor(key))
        return model.to(device).eval()


@contextmanager
def on_device(
    device: torch.device, modules: Iterable[Any], offload: bool
) -> Iterator[None]:
    """Within the block, ``modules`` (anything with ``.to``) on ``device``. With
    ``offload`` (low-VRAM mode) they wait on the CPU outside it, so that the GPU holds
    only the models in use; without, nothing moves."""
    if not offload:
        yield
        return
    for module in modules:
        module.to(device)
    try:
        yield
    finally:
        for module in modules:
            module.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()


def fetch_weights(
    repo: str, local_dir: str | None = None, files: list[str] | None = None
) -> str:
    """Local folder of pretrained weights: ``repo`` itself if it is a folder, else the
    Hugging Face repository, downloaded on first use into the Hugging Face cache, or
    into ``<local_dir>/<repo>``; ``files``: only the files matching these patterns."""
    if os.path.isdir(repo):
        return repo
    folder = os.path.join(local_dir, repo) if local_dir else None
    return snapshot_download(repo, local_dir=folder, allow_patterns=files)


# ----------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal embedding of a scalar (e.g. a node index), then a linear layer."""

    def __init__(self, dim: int, num_freqs: int = 128, max_period: float = 10000.0):
        super().__init__()
        index = torch.arange(num_freqs, dtype=torch.float32)
        freqs = torch.exp(-math.log(max_period) * index / num_freqs)
        self.register_buffer("frequencies", freqs, persistent=False)
        self.linear = nn.Linear(2 * num_freqs, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[..., None] * self.frequencies
        return self.linear(torch.cat([x.sin(), x.cos()], dim=-1))


class FrequencyEmbedding(nn.Module):
    """NeRF-style embedding of 3D positions: [x, sin(2^i x), cos(2^i x)]."""

    def __init__(self, num_freqs: int = 8, input_dim: int = 3):
        super().__init__()
        self.register_buffer(
            "frequencies", 2.0 ** torch.arange(num_freqs).float(), persistent=False
        )
        self.out_dim = input_dim * (2 * num_freqs + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed = (x[..., None] * self.frequencies).view(*x.shape[:-1], -1)
        return torch.cat([x, embed.sin(), embed.cos()], dim=-1)


def rope_frequencies(
    positions: torch.Tensor, dim: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary embedding (cos, sin), each (S, dim), of (S,) positions (frame indices)."""
    inv_freq = 1.0 / base ** (
        torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) / dim
    )
    phases = torch.outer(positions.float(), inv_freq)
    return (
        phases.cos().repeat_interleave(2, dim=1),
        phases.sin().repeat_interleave(2, dim=1),
    )


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved channel pairs of (B, H, N, D) ``x`` by (B, N, D) angles."""
    cos, sin = cos[:, None], sin[:, None]
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(-2)
    return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)


# ----------------------------------------------------------------------
# Decoupler / coupler block
# ----------------------------------------------------------------------


class SelfAttention(nn.Module):
    """Multi-head self-attention with a fused QKV projection and RMS-normalized q, k.

    With q/k normalization, the attention logits are not rescaled (scale 1), as in
    the trained models.
    """

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.RMSNorm(dim // num_heads)
        self.k_norm = nn.RMSNorm(dim // num_heads)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = (
            self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        )
        # Normalized in float32 under autocast too, as the layer norms.
        q, k = self.q_norm(q.float()), self.k_norm(k.float())
        x = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class MLP(nn.Module):
    """Two linear layers with a GELU between them: the feed-forward of
    ``TransformerBlock``."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm self-attention + MLP block (layer norms computed in float32)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_attn = FP32LayerNorm(dim, eps=1e-5)
        self.attn = SelfAttention(dim, num_heads)
        self.norm_mlp = FP32LayerNorm(dim, eps=1e-5)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x))
        return x + self.mlp(self.norm_mlp(x))


# ----------------------------------------------------------------------
# Motion diffusion model block
# ----------------------------------------------------------------------


def autocast_attention(
    device: torch.device, dtype: torch.dtype | None
) -> torch.autocast:
    """Autocast to ``dtype`` of the motion diffusion model's attentions (None: off)."""
    return torch.autocast(
        device.type, dtype=dtype or torch.float32, enabled=dtype is not None
    )


def _frames_to_sequence(x: torch.Tensor, num_frames: int) -> torch.Tensor:
    """(B*T, N, D) -> (B, T*N, D): all frames of a sequence attend together."""
    return x.reshape(-1, num_frames * x.shape[1], x.shape[2])


def _sequence_to_frames(x: torch.Tensor, num_frames: int) -> torch.Tensor:
    """(B, T*N, D) -> (B*T, N, D), inverse of ``_frames_to_sequence``."""
    return x.reshape(x.shape[0] * num_frames, -1, x.shape[2])


class DiTAttention(nn.Module):
    """Multi-head self- or cross-attention of the motion diffusion model, with
    RMS-normalized q and k."""

    def __init__(self, dim: int, num_heads: int, context_dim: int | None = None):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        inner_dim = num_heads * self.head_dim
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim or dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim or dim, inner_dim, bias=False)
        self.norm_q = RMSNorm(self.head_dim, eps=1e-6)
        self.norm_k = RMSNorm(self.head_dim, eps=1e-6)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim)])  # to_out.0, as trained

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, N, dim) queries.
            context: (B, M, context_dim) keys and values (cross-attention only).
            rope: (cos, sin), each (B, N, head_dim), applied to q and k
                (self-attention only).
        """
        B, H, D = x.shape[0], self.num_heads, self.head_dim
        kv_input = x if context is None else context
        query = self.to_q(x).view(B, -1, H, D).transpose(1, 2)
        key = self.to_k(kv_input).view(B, -1, H, D).transpose(1, 2)
        value = self.to_v(kv_input).view(B, -1, H, D).transpose(1, 2)
        query, key = self.norm_q(query), self.norm_k(key)
        if rope is not None:
            query, key = apply_rope(query, *rope), apply_rope(key, *rope)
        x = F.scaled_dot_product_attention(query, key, value)
        return self.to_out[0](x.transpose(1, 2).reshape(B, -1, H * D))


class DiTBlock(nn.Module):
    """Motion diffusion model block, on the node tokens of every frame.

    1. (Second half of the blocks) U-Net skip connection from a first-half block.
    2. Self-attention over the tokens of all frames together, with rotary
       embeddings of the frame index.
    3. Cross-attention of each frame's tokens to that frame's video features.
    4. Feed-forward.
    5. Cross-attention of all tokens to the identity, shared by every frame.

    The attentions (2, 3, 5) can run under autocast (``dtype``); the skip connection,
    the feed-forward and the residual stream always run in float32.

    Args:
        dim: Token width.
        num_heads: Attention heads.
        video_dim: Channels of the video features.
        identity_dim: Channels of the identity tokens.
        mlp_ratio: Feed-forward width, as a multiple of ``dim``.
        skip: Whether the block takes a skip connection (step 1).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        video_dim: int,
        identity_dim: int,
        mlp_ratio: float = 4.0,
        skip: bool = False,
    ):
        super().__init__()
        self.skip_linear = nn.Linear(2 * dim, dim) if skip else None
        self.skip_norm = FP32LayerNorm(dim, eps=1e-5) if skip else None
        self.norm_self = FP32LayerNorm(dim, eps=1e-5)
        self.self_attn = DiTAttention(dim, num_heads)
        self.norm_video = FP32LayerNorm(dim, eps=1e-5)
        self.video_attn = DiTAttention(dim, num_heads, context_dim=video_dim)
        self.norm_ff = FP32LayerNorm(dim, eps=1e-5)
        self.ff = FeedForward(dim, activation_fn="gelu", inner_dim=int(dim * mlp_ratio))
        self.norm_identity = FP32LayerNorm(dim, eps=1e-5)
        self.identity_attn = DiTAttention(dim, num_heads, context_dim=identity_dim)

    def forward(
        self,
        x: torch.Tensor,
        video: torch.Tensor,
        identity: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        num_frames: int,
        skip: torch.Tensor | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B*T, N, dim) float32 tokens of every frame.
            video: (B*T, S, video_dim) video features of every frame.
            identity: (B, L, identity_dim) identity tokens.
            rope: (cos, sin), each (B*T, N, head_dim).
            num_frames: T.
            skip: (B*T, N, dim) output of the matching first-half block.
            dtype: Autocast dtype of the attentions (None: float32).
        """
        if self.skip_linear is not None:
            x = self.skip_norm(self.skip_linear(torch.cat([skip, x], dim=-1)))

        rope = tuple(_frames_to_sequence(r, num_frames) for r in rope)
        with autocast_attention(x.device, dtype):
            attn = self.self_attn(
                _frames_to_sequence(self.norm_self(x), num_frames), rope=rope
            )
        x = x + _sequence_to_frames(attn, num_frames)
        with autocast_attention(x.device, dtype):
            attn = self.video_attn(self.norm_video(x), context=video)
        x = x + attn
        x = x + self.ff(self.norm_ff(x))

        # Each frame attends to the same identity: one query sequence per video.
        queries = _frames_to_sequence(self.norm_identity(x), num_frames)
        with autocast_attention(x.device, dtype):
            attn = self.identity_attn(queries, context=identity)
        return x + _sequence_to_frames(attn, num_frames)
