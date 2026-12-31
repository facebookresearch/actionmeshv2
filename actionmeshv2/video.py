# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Video input: load frames, mask the subject, crop it into squares.

Every frame gets a mask: its own alpha, or one from RMBG-1.4 (``BackgroundRemover``),
which only handles simple, flat backgrounds: for a real video, extract the subject
first (e.g. with SAM 2). The frames are then cropped with one box shared by all of
them, with a margin, into RGBA squares, which each model composites as it expects
(``on_white``).
"""

import os
import re
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from actionmeshv2.models.layers import fetch_weights
from PIL import Image
from transformers import AutoModelForImageSegmentation

FRAME_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def load_frames(
    path: str, start_frame: int = 0, stride: int = 1, max_frames: int | None = None
) -> list[Image.Image]:
    """RGBA frames of a video file, or of a folder of images in file-name order, with
    numbers compared as numbers (``frame_2`` before ``frame_10``). Raises a
    ``ValueError`` if no frame is read.

    Args:
        path: Video file or folder of images.
        start_frame: Zero-based index of the first frame kept.
        stride: Positive step between frames.
        max_frames: Positive frame limit (None: all).
    """
    if start_frame < 0:
        raise ValueError("start_frame must be nonnegative")
    if stride < 1:
        raise ValueError("stride must be positive")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")

    if os.path.isdir(path):
        names = sorted(
            (
                n
                for n in os.listdir(path)
                if n.lower().endswith(FRAME_EXTENSIONS) and not n.startswith(".")
            ),
            key=_natural_key,
        )
        names = names[start_frame::stride][:max_frames]
        frames = [Image.open(os.path.join(path, n)).convert("RGBA") for n in names]
    else:
        frames = _read_video(path, start_frame, stride, max_frames)
    if not frames:
        raise ValueError(f"no frames read from {path}")
    return frames


def _read_video(
    path: str, start_frame: int, stride: int, max_frames: int | None
) -> list[Image.Image]:
    """RGBA frames of a video file (see ``load_frames``)."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    frames = []
    index = 0
    while max_frames is None or len(frames) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        if index >= start_frame and (index - start_frame) % stride == 0:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)))
        index += 1
    capture.release()
    return frames


def _natural_key(name: str) -> tuple[list[int | str], str]:
    """Sort key of a file name whose digit runs compare as numbers."""
    parts = re.split(r"(\d+)", name)
    return [int(part) if i % 2 else part for i, part in enumerate(parts)], name


def video_fps(path: str) -> float | None:
    """Frame rate of a video file (None for a folder of frames or if unknown)."""
    if os.path.isdir(path):
        return None
    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return fps or None


def preprocess_frames(
    frames: list[Image.Image],
    background_remover: Callable[[Image.Image], Image.Image],
    padding: float = 0.1,
) -> list[Image.Image]:
    """RGBA frames of the subject, cropped into squares with one box shared by all
    frames, so that the subject's motion in the video is kept.

    Args:
        frames: The video frames, all of the same size.
        background_remover: Gives a frame without a valid alpha mask the mask of its
            subject (``BackgroundRemover``).
        padding: Margin around the crop box, as a fraction of its size.
    """
    sizes = sorted({frame.size for frame in frames})
    if len(sizes) > 1:
        raise ValueError(f"the frames must all have the same size, got {sizes}")
    frames = [background_remover(frame) for frame in frames]
    boxes = [frame.getchannel("A").getbbox() for frame in frames]
    if None in boxes:
        raise ValueError("a frame has an empty alpha mask")
    box = (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )
    return [_crop_square(frame, box, padding) for frame in frames]


def _crop_square(
    frame: Image.Image, box: tuple[int, int, int, int], padding: float
) -> Image.Image:
    """RGBA crop of a frame to an (x0, y0, x1, y1) box, padded with transparent pixels
    to a square with a margin of ``padding`` times its side."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    side = max(width, height)
    margin = int(side * padding)
    extra_x, extra_y = side - width, side - height
    left, top = extra_x // 2, extra_y // 2
    crop = np.asarray(frame.convert("RGBA"))[y0:y1, x0:x1]
    return Image.fromarray(
        np.pad(
            crop,
            (
                (margin + top, margin + extra_y - top),
                (margin + left, margin + extra_x - left),
                (0, 0),
            ),
        )
    )


def on_white(frame: Image.Image) -> Image.Image:
    """The RGB image of an RGBA frame composited on white."""
    rgba = torch.from_numpy(np.array(frame.convert("RGBA"))).float() * (1.0 / 255.0)
    alpha = rgba[..., 3:]
    rgb = rgba[..., :3] * alpha + (1.0 - alpha)
    return Image.fromarray((rgb.numpy() * 255).astype(np.uint8))


class BackgroundRemover:
    """Background removal with RMBG-1.4, for frames without a valid alpha mask and
    simple, flat backgrounds; the model is loaded on first use.

    Args:
        device: Device of the model.
        weights: Hugging Face repository or local folder of the RMBG weights.
        local_dir: Download folder, as in ``ActionMeshV2.from_pretrained``.
    """

    def __init__(
        self,
        device: str | torch.device,
        weights: str = "briaai/RMBG-1.4",
        local_dir: str | None = None,
    ):
        self.device = device
        self.weights = weights
        self.local_dir = local_dir
        self._model: Any = None

    @property
    def model(self) -> Any:
        """RMBG-1.4, loaded on first use."""
        if self._model is None:
            folder = fetch_weights(
                self.weights, self.local_dir, ["*.json", "*.py", "*.safetensors"]
            )
            model = AutoModelForImageSegmentation.from_pretrained(
                folder, trust_remote_code=True
            )
            self._model = model.to(self.device).eval()
        return self._model

    @torch.no_grad()
    def __call__(self, frame: Image.Image) -> Image.Image:
        """The frame (RGBA) with its own alpha if valid, else with the subject's mask."""
        if has_valid_alpha(frame):
            return frame
        rgb = np.array(frame.convert("RGB"))
        image = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1)[None]
        image = F.interpolate(
            image, size=(1024, 1024), mode="bilinear", align_corners=False
        )
        image = (image / 255.0 - 0.5).to(self.device)  # RMBG's normalization
        mask = self.model(image)[0][0]  # the finest of its side outputs
        mask = F.interpolate(
            mask, size=rgb.shape[:2], mode="bilinear", align_corners=False
        )[0]
        mask = (mask - mask.min()) / (mask.max() - mask.min())
        mask = _refine_mask((mask[0] * 255).cpu().numpy().astype(np.uint8))
        return Image.fromarray(np.concatenate([rgb, mask[..., None]], axis=2))


def has_valid_alpha(frame: Image.Image, min_ratio: float = 0.01) -> bool:
    """Whether a frame has an alpha mask with at least ``min_ratio`` of its pixels
    foreground, and as many background (``BackgroundRemover`` keeps such masks)."""
    if frame.mode != "RGBA":
        return False
    alpha = np.asarray(frame.getchannel("A"))
    foreground = np.count_nonzero(alpha > 127)
    min_count = int(alpha.size * min_ratio)
    return foreground >= min_count and alpha.size - foreground >= min_count


def _refine_mask(mask: np.ndarray, min_size: int = 200) -> np.ndarray:
    """Otsu-binarized mask without connected components under ``min_size`` pixels."""
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_size
    keep[0] = False  # the background
    return keep[labels].astype(np.uint8) * 255
