# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Rectified-flow sampling (Euler) with classifier-free guidance on the video.

Noisy samples are ``x_s = (1 - s) x + s * noise`` for a flow step ``s`` in [0, 1]
(the model receives ``1000 * s``), and the model predicts the velocity
``x - noise``. Some frames can be given:

- noise-free frames (``known``) enter at flow step 0 and are never updated;
- pinned frames (``pinned``) are denoised like the others, but after every step
  they are reset to their given value, noised to the current flow step.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from tqdm import tqdm

# velocity = model(x, flow_step, video_features)
VelocityModel = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class FlowSampler:
    """Euler sampler: ``num_steps`` steps on a schedule shifted towards the noise by
    ``shift``, with classifier-free guidance of strength ``guidance_scale``."""

    num_steps: int = 15
    shift: float = 3.0
    guidance_scale: float = 1.4

    def schedule(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """(S,) model times (1000 x the flow step) and (S + 1,) flow steps decreasing
        from 1 to 0, shifted towards 1 (S = ``num_steps``)."""
        steps = np.linspace(1, self.num_steps, self.num_steps) / self.num_steps
        steps = self.shift * steps / (1 + (self.shift - 1) * steps)
        times = (torch.from_numpy(steps).to(torch.float32).to(device) * 1000).flip(0)
        return times, torch.cat([times / 1000, torch.zeros(1, device=device)])

    @torch.no_grad()
    def sample(
        self,
        model: VelocityModel,
        noise: torch.Tensor,
        video_features: torch.Tensor,
        known: torch.Tensor,
        known_values: torch.Tensor,
        pinned: torch.Tensor,
        progress: bool = False,
    ) -> torch.Tensor:
        """Denoise ``noise`` into node sequences.

        Args:
            model: Velocity model, see ``VelocityModel``.
            noise: (B, T, K, 9) initial noise.
            video_features: (B, T, S, D) video features; the unconditional branch of
                the guidance gets them zeroed.
            known: (B, T) noise-free frames.
            known_values: (B, T, K, 9) values of the noise-free and pinned frames.
            pinned: (B, T) pinned frames.
            progress: Show a progress bar.

        Returns:
            (B, T, K, 9) samples.
        """
        times, flow_steps = self.schedule(noise.device)
        x = torch.where(known[..., None, None], known_values, noise)
        pinned_noise = noise[pinned].float()
        pinned_values = known_values[pinned].float()

        # Guidance batch: [without video, with video].
        video_cfg = torch.cat([torch.zeros_like(video_features), video_features])
        known_cfg = torch.cat([known, known]).to(x.dtype)
        for i in tqdm(
            range(self.num_steps), desc="Flow steps", disable=not progress, leave=False
        ):
            # Known frames stay at flow step 0.
            flow_step = times[i].expand_as(known_cfg) * (1 - known_cfg)
            v_uncond, v_cond = model(torch.cat([x, x]), flow_step, video_cfg).chunk(2)
            velocity = v_uncond + self.guidance_scale * (v_cond - v_uncond)

            step = x.float() + (flow_steps[i] - flow_steps[i + 1]) * velocity.float()
            x[~known] = step[~known].to(x.dtype)
            s = flow_steps[i + 1]
            x[pinned] = ((1 - s) * pinned_values + s * pinned_noise).to(x.dtype)
        return x
