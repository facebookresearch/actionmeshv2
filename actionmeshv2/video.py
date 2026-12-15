# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Video input: load frames, isolate the subject, crop it on a white square canvas."""

import logging
import os
import re
from collections.abc import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from actionmeshv2.models.layers import fetch_weights
from PIL import Image
from skimage.measure import label
from skimage.morphology import remove_small_objects
from transformers import AutoModelForImageSegmentation

logger: logging.Logger = logging.getLogger(__name__)

FRAME_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def load_frames(
    path: str, start_frame: int = 0, stride: int = 1, max_frames: int | None = None
) -> list[Image.Image]:
    """RGBA frames of a video file, or of a folder of images in file-name order, with
    numbers compared as numbers (``frame_2`` before ``frame_10``).

    Args:
        path: Video file or folder of images.
        start_frame: First frame kept.
        stride: Keep one frame in ``stride``.
        max_frames: Keep at most this many frames (None: all).
    """
    if os.path.isdir(path):
        names = sorted(
            (n for n in os.listdir(path) if n.lower().endswith(FRAME_EXTENSIONS)),
            key=_natural_key,
        )
        names = names[start_frame::stride][:max_frames]
        return [Image.open(os.path.join(path, name)).convert("RGBA") for name in names]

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
    background_remover: Callable[[Image.Image], Image.Image] | None = None,
    padding: float = 0.1,
) -> list[Image.Image]:
    """RGB frames of the subject on a white square canvas.

    Frames with an alpha mask (their own, or from ``background_remover``) are cropped
    with one box shared by all frames, so that the subject's motion in the video is
    kept, and composited on white. Other frames (e.g. a subject already on white) are
    only padded to a square, with a warning if their borders are not white.

    Args:
        frames: The video frames.
        background_remover: Gives a frame the alpha mask of its subject (e.g.
            ``BackgroundRemover``); None: the frames' own alpha, if any.
        padding: Margin around the crop box, as a fraction of its size.
    """
    if background_remover is not None:
        frames = [background_remover(frame) for frame in frames]
    elif not any(_has_transparency(frame) for frame in frames):
        if not _white_borders(frames):
            logger.warning(
                "The frames have no alpha mask and their borders are not white: the "
                "subject should be alone on a white background. Extract it first (e.g. "
                "with SAM 2), or use --remove_background on a simple, flat background "
                "(a background_remover in Python)."
            )
        return [_pad_to_white_square(frame) for frame in frames]

    rgba = [
        torch.from_numpy(np.array(frame.convert("RGBA"))).permute(2, 0, 1).float()
        * (1.0 / 255.0)
        for frame in frames
    ]
    boxes = [_alpha_box(image[3]) for image in rgba]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)

    outputs = []
    for image in rgba:
        crop = _crop_square(image, (x0, y0, x1 - x0, y1 - y0), padding)
        alpha = crop[3:4]
        rgb = crop[:3] * alpha + (1.0 - alpha)
        outputs.append(
            Image.fromarray((rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        )
    return outputs


def _white_borders(frames: list[Image.Image], min_fraction: float = 0.9) -> bool:
    """Whether the outer pixels of the first, middle and last frames are mostly white."""
    for index in sorted({0, len(frames) // 2, len(frames) - 1} if frames else set()):
        rgb = np.asarray(frames[index].convert("RGB"))
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        if np.mean(border.min(axis=-1) >= 235) < min_fraction:
            return False
    return True


def _has_transparency(frame: Image.Image) -> bool:
    """Whether a frame has an alpha channel with transparent pixels."""
    return frame.mode == "RGBA" and frame.getchannel("A").getextrema()[0] < 255


def _pad_to_white_square(frame: Image.Image) -> Image.Image:
    """The frame (RGB) centred on a white square canvas."""
    rgb = frame.convert("RGB")
    side = max(rgb.size)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
    return canvas


def _alpha_box(alpha: torch.Tensor) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) box of the nonzero pixels of an (H, W) alpha mask."""
    rows = torch.nonzero(alpha.any(dim=1))[:, 0]
    cols = torch.nonzero(alpha.any(dim=0))[:, 0]
    if len(rows) == 0:
        raise ValueError("a frame has an empty alpha mask")
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def _crop_square(
    image: torch.Tensor, box: tuple[int, int, int, int], padding: float
) -> torch.Tensor:
    """(C, S, S) crop of a (C, H, W) image to an (x, y, w, h) box, padded to a square
    with a margin of ``padding`` times its side."""
    x, y, w, h = box
    side = max(w, h)
    pad_x = int(side * padding) + (side - w) // 2
    pad_y = int(side * padding) + (side - h) // 2
    return F.pad(
        image[:, y : y + h, x : x + w], (pad_x, pad_x, pad_y, pad_y), value=0.0
    )


class BackgroundRemover:
    """Background removal with RMBG-1.4, for simple, flat backgrounds (frames with a
    valid alpha mask are kept).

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
        # The repository also holds ONNX and PyTorch copies of the weights.
        folder = fetch_weights(weights, local_dir, ["*.json", "*.py", "*.safetensors"])
        self.model = AutoModelForImageSegmentation.from_pretrained(
            folder, trust_remote_code=True
        )
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, frame: Image.Image) -> Image.Image:
        """The frame with the subject's mask as alpha (RGBA)."""
        if frame.mode == "RGBA" and _valid_alpha(np.array(frame)[..., 3]):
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
        return Image.fromarray(
            np.concatenate([rgb, mask[..., None]], axis=2), mode="RGBA"
        )


def _valid_alpha(alpha: np.ndarray, min_ratio: float = 0.01) -> bool:
    """Whether at least ``min_ratio`` of the (H, W) ``alpha`` pixels are foreground,
    and as many background."""
    foreground = np.count_nonzero(alpha > 127)
    min_count = int(alpha.size * min_ratio)
    return foreground >= min_count and alpha.size - foreground >= min_count


def _refine_mask(mask: np.ndarray, min_size: int = 200) -> np.ndarray:
    """Otsu-binarized mask without connected components under ``min_size`` pixels."""
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cleaned = remove_small_objects(label(binary), min_size=min_size)
    return (cleaned > 0).astype(np.uint8) * 255
