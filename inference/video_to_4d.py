# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Animate a 3D asset from a video.

Video → 4D (the asset is generated from the first frame):

    python inference/video_to_4d.py --input video.mp4 --output output/

{Video + 3D} → 4D (the asset is given, posed as the first frame, Y-up):

    python inference/video_to_4d.py --input video.mp4 --asset asset.glb --output output/

Frames with an alpha mask are cropped by it; the others get one from RMBG-1.4, which
only handles simple, flat backgrounds: for a real video, extract the subject first
(e.g. with SAM 2). --start_frame sets the first frame, which the asset is posed as.

Writes output/nodes.npz (the node sequence) and the animated asset: a mesh as
output/animated.glb (--glb_format), or, with --representation gaussians, 3D Gaussians
as output/gaussians/frame_###.ply.
"""

import argparse
import logging
import os

from actionmeshv2.pipeline import (
    ActionMeshV2,
    ActionMeshV2Config,
    REPRESENTATIONS,
    validate_mps_workflow,
)
from actionmeshv2.representations.base import DEFAULT_FPS
from actionmeshv2.representations.gaussians.representation import check_gaussians_file
from actionmeshv2.representations.mesh.representation import (
    check_mesh_file,
    GLB_FORMATS,
)
from actionmeshv2.video import (
    BackgroundRemover,
    load_frames,
    preprocess_frames,
    video_fps,
)

logger: logging.Logger = logging.getLogger("actionmeshv2")


def _parser() -> argparse.ArgumentParser:
    """The command-line options, in groups."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    files = parser.add_argument_group("files")
    files.add_argument("--input", required=True, help="Video file, or folder of frames")
    files.add_argument(
        "--asset",
        help="Asset to animate, Y-up and posed as the first frame: a mesh (GLB/OBJ), or "
        "3D Gaussians (PLY) with --representation gaussians; default: generated",
    )
    files.add_argument(
        "--representation",
        choices=REPRESENTATIONS,
        default="mesh",
        help="Representation of the asset: mesh or gaussians (default: %(default)s)",
    )
    files.add_argument("--output", required=True, help="Output folder")

    video = parser.add_argument_group("video frames")
    video.add_argument(
        "--start_frame", type=int, default=0, help="First frame (the asset's pose)"
    )
    video.add_argument("--stride", type=int, default=1, help="Keep every n-th frame")
    video.add_argument(
        "--max_frames", type=int, default=None, help="At most this many frames"
    )

    outputs = parser.add_argument_group("outputs")
    outputs.add_argument(
        "--glb_format",
        choices=GLB_FORMATS,
        default="skinned",
        help="Mesh: animated.glb as a glTF skin with 1,024 joints (lightest; up to 4 "
        "joints per vertex) or with one morph target per frame (exact, larger); "
        "default: %(default)s",
    )
    outputs.add_argument(
        "--fps",
        type=float,
        default=None,
        help=f"Mesh: playback rate (default: the video's, or {DEFAULT_FPS:g} for a "
        "folder of frames, divided by --stride)",
    )
    outputs.add_argument(
        "--save_frames",
        action="store_true",
        help="Mesh: also save the animated mesh at every frame (frames/), e.g. for "
        "computing metrics",
    )

    models = parser.add_argument_group("models")
    models.add_argument(
        "--weights",
        default="facebook/ActionMeshV2",
        help="ActionMeshV2 weights (HF repo or folder; default: %(default)s)",
    )
    models.add_argument(
        "--dinov2",
        default="facebook/dinov2-large",
        help="DINOv2 weights, the video encoder (HF repo or folder; default: "
        "%(default)s)",
    )
    models.add_argument(
        "--triposg",
        default="VAST-AI/TripoSG",
        help="TripoSG weights for meshes (HF repo or folder; default: %(default)s)",
    )
    models.add_argument(
        "--triposplat",
        default="VAST-AI/TripoSplat",
        help="TripoSplat weights for 3D Gaussians (HF repo or folder; default: "
        "%(default)s)",
    )
    models.add_argument(
        "--rmbg",
        default="briaai/RMBG-1.4",
        help="RMBG-1.4 weights, for frames without alpha (HF repo or folder; "
        "default: %(default)s)",
    )
    models.add_argument(
        "--local_dir",
        help="Download folder of the weights (default: the Hugging Face cache)",
    )

    run = parser.add_argument_group("run")
    run.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: %(default)s)"
    )
    run.add_argument(
        "--device", default="cuda", help="e.g. cuda:1 or mps (default: %(default)s)"
    )
    run.add_argument(
        "--low_vram",
        action="store_true",
        help="Less GPU memory: models wait on the CPU, each moved to the GPU only "
        "while used (same results, slower)",
    )
    run.add_argument("--quiet", action="store_true", help="No progress messages")
    return parser


def _check_files(args: argparse.Namespace) -> None:
    """Raise before anything is loaded if the asset or the output folder would be
    refused."""
    validate_mps_workflow(
        args.device, args.representation, extracts_mesh=args.asset is None
    )
    if os.path.isfile(args.output):
        raise ValueError(f"--output must be a folder, {args.output} is a file")
    if args.asset is not None:
        if args.representation == "gaussians":
            check_gaussians_file(args.asset)
        else:
            check_mesh_file(args.asset)


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args = _parser().parse_args()
    _check_files(args)
    frames = load_frames(args.input, args.start_frame, args.stride, args.max_frames)
    window_size = ActionMeshV2Config.window_size
    if len(frames) < window_size:
        raise ValueError(
            f"at least {window_size} frames are needed, got {len(frames)} from "
            f"{args.input}"
        )
    frames = preprocess_frames(
        frames, BackgroundRemover(args.device, args.rmbg, args.local_dir)
    )

    amv2 = ActionMeshV2.from_pretrained(
        args.weights,
        representation=args.representation,
        dinov2=args.dinov2,
        triposg=args.triposg,
        triposplat=args.triposplat,
        local_dir=args.local_dir,
        device=args.device,
        verbose=not args.quiet,
        seed=args.seed,
        low_vram=args.low_vram,
    )
    amv2.load_models(generate=args.asset is None)
    animation = amv2.animate(frames, args.asset)
    if args.representation == "gaussians":
        animation.save(args.output)
    else:
        fps = args.fps or (video_fps(args.input) or DEFAULT_FPS) / args.stride
        animation.save(
            args.output,
            fps=fps,
            save_frames=args.save_frames,
            glb_format=args.glb_format,
        )
    logger.info(f"Saved to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
