<div align="center">

<p>
<img src="assets/readme/title.svg#gh-light-mode-only" alt="ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation">
<img src="assets/readme/title_dark.svg#gh-dark-mode-only" alt="ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation">
</p>

<a href="https://remysabathier.github.io/RemySabathier/">Remy Sabathier</a><sup>1,3</sup>,&nbsp;
<a href="https://d-novotny.github.io/">David Novotny</a><sup>2</sup>,&nbsp;
<a href="https://geometry.cs.ucl.ac.uk/">Niloy J. Mitra</a><sup>3</sup>,&nbsp;
<a href="https://tmonnier.com/">Tom Monnier</a><sup>1</sup>
<br>
<sup>1</sup>Meta Reality Labs&emsp;<sup>2</sup>SpAItial&emsp;<sup>3</sup>University College London

<a href="#"><img src="assets/readme/badge_arxiv.svg" alt="arXiv"></a>
<a href="https://actionmeshv2.rsabathier.com/"><img src="assets/readme/badge_project_page.svg" alt="Project Page"></a>
<a href="https://huggingface.co/spaces/facebook/ActionMeshV2"><img src="assets/readme/badge_demo.svg" alt="Demo"></a>

</div>

## Overview

**ActionMeshV2** is a fast model for animating 3D assets, as meshes or 3D Gaussians, from
videos of any length. It supports two modes:

- **Video → 4D** (main): generate an animated 3D asset from a video
- **{Video + 3D} → 4D**: animate an existing 3D asset w.r.t. the video

## Installation

You need an NVIDIA GPU and [PyTorch](https://pytorch.org/get-started) >= 2.4 with
torchvision, for your CUDA version.

```bash
git clone https://github.com/facebookresearch/ActionMeshV2.git
cd ActionMeshV2
git submodule update --init --recursive  # third_party/: TripoSG, TripoSplat, TripoSplat-Training
pip install -r requirements.txt
pip install -e .
pip install diso --no-build-isolation  # compiles against your PyTorch (needs the CUDA toolkit)
pip install gsplat --no-binary gsplat --no-build-isolation  # 3D Gaussians only, compiles too
```

The weights are downloaded from Hugging Face on first use (into its cache, or `--local_dir <folder>`):

| Model | Source |
|-------|--------|
| ActionMeshV2 (motion diffusion model; decoupler and coupler of the chosen representation) | [facebook/ActionMeshV2](https://huggingface.co/facebook/ActionMeshV2) |
| DINOv2 (video encoder) | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) |
| TripoSG (meshes: VAE, image-to-3D) | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) |
| TripoSplat (3D Gaussians only: VAE, image-to-3D, DINOv3, FLUX.2 VAE encoder) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) |
| RMBG-1.4 (optional `--remove_background`, for flat backgrounds) | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) |

## Quick start

On a GPU with less memory, add `--low_vram` (`low_vram=True` in Python): the models wait on
the CPU, each moved to the GPU only while it is used. Same results, slower.

### Video → 4D

```bash
# Mesh
python inference/video_to_4d.py --input assets/examples/alien.mp4 --output output/alien
# 3D Gaussians
python inference/video_to_4d.py --input assets/examples/robot_dance.mp4 --representation gaussians --output output/robot_dance
```

### {Video + 3D} → 4D

The asset should be posed as the first frame of the video (see [Input](#input)).

```bash
# Mesh
python inference/video_to_4d.py --input assets/examples/kangaroo.mp4 --asset assets/examples/kangaroo.glb --output output/kangaroo
# 3D Gaussians
python inference/video_to_4d.py --input assets/examples/camel.mp4 --asset assets/examples/camel.ply --representation gaussians --output output/camel
```

### Python

```python
from actionmeshv2.pipeline import ActionMeshV2
from actionmeshv2.video import load_frames, preprocess_frames

amv2 = ActionMeshV2.from_pretrained()  # representation="gaussians" for 3D Gaussians
frames = preprocess_frames(load_frames("video.mp4"))
animation = amv2.animate(frames, asset="mesh.glb")  # or "gaussians.ply"; "asset=None": Video → 4D
animation.save("output/", fps=24)
```

### Decouple / couple

The factorization on its own: decouple an asset (mesh or 3D Gaussians) into its pose and its
identity, animate the pose in any way, then couple the identity with the new poses to decode
the asset in them (new meshes are decoded by TripoSG, without UVs or textures):

```python
from actionmeshv2.pipeline import ActionMeshV2

amv2 = ActionMeshV2.from_pretrained()  # representation="gaussians" for 3D Gaussians

# asset -> pose (its 128 reference nodes) + identity
factorization = amv2.decouple("mesh.glb")  # or "gaussians.ply"
pose, identity = factorization.node_positions, factorization.identity  # (128, 3), (L, 64)

# Animate the pose: node positions (T, 128, 3) and rotations from the reference pose
# (T, 128, 3, 3), in the frame of the asset
new_positions, new_rotations = ...

# new poses + identity -> the asset in each new pose
assets = amv2.couple(factorization, new_positions, new_rotations)  # T meshes or Gaussians
```

## Examples

We provide example inputs in `assets/examples/`, with the output you should get, to test
your installation (commands in [Quick start](#quick-start)):

| Example | Type | Expected output |
|---------|------|-----------------|
| `alien.mp4` | ![Video → 4D](https://img.shields.io/badge/Video_%E2%86%92_4D-3b5bdb) ![Mesh](https://img.shields.io/badge/Mesh-4c9c80)<br>![Synthetic](https://img.shields.io/badge/Synthetic-a855f7)<br>![91 frames](https://img.shields.io/badge/91_frames-6b7280) | <img src="assets/readme/alien.gif" width="120"><br><sub>`render_mesh_blender.py --azimuth -90`</sub> |
| `kangaroo.mp4` + `kangaroo.glb` | ![{Video + 3D} → 4D](https://img.shields.io/badge/%7BVideo_%2B_3D%7D_%E2%86%92_4D-6c5ce7) ![Mesh](https://img.shields.io/badge/Mesh-4c9c80)<br>![Real](https://img.shields.io/badge/Real-2ea44f)<br>![46 frames](https://img.shields.io/badge/46_frames-6b7280) | <img src="assets/readme/kangaroo.gif" width="120"><br><sub>`render_mesh_blender.py --azimuth 90`</sub> |
| `robot_dance.mp4` | ![Video → 4D](https://img.shields.io/badge/Video_%E2%86%92_4D-3b5bdb) ![3D Gaussians](https://img.shields.io/badge/3D_Gaussians-e07b39)<br>![Synthetic](https://img.shields.io/badge/Synthetic-a855f7)<br>![91 frames](https://img.shields.io/badge/91_frames-6b7280) | <img src="assets/readme/robot_dance.gif" width="120"><br><sub>`render_gaussians.py --fps 12`</sub> |
| `camel.mp4` + `camel.ply` | ![{Video + 3D} → 4D](https://img.shields.io/badge/%7BVideo_%2B_3D%7D_%E2%86%92_4D-6c5ce7) ![3D Gaussians](https://img.shields.io/badge/3D_Gaussians-e07b39)<br>![Real](https://img.shields.io/badge/Real-2ea44f)<br>![90 frames](https://img.shields.io/badge/90_frames-6b7280) | <img src="assets/readme/camel.gif" width="120"><br><sub>`render_gaussians.py --azimuth -90`</sub> |

## Input

- `--input`: a video file, or a folder of frames (sorted by file name), of at least 16 frames.
- `--start_frame`, `--stride`, `--max_frames` select the frames.
- `--asset` ({Video + 3D} → 4D): a mesh (GLB) or 3D Gaussians (PLY), posed as the first
  frame of the video (pick it with `--start_frame`), with Y as up axis (the glTF convention).
  A mesh keeps its topology, UVs and textures.

> **Tip:** the subject should be isolated: frames with an alpha mask, or the subject on a
> white background. For real videos, extract it first, e.g. with the
> [SAM 2 demo](https://sam2.metademolab.com/demo); `--remove_background` (RMBG-1.4) only
> removes simple, flat backgrounds.

## Output

| | Mesh | 3D Gaussians |
|---|---|---|
| Animated asset | `animated.glb` (Blender, any glTF viewer): a glTF skin with up to 4 joints per vertex, or one morph target per frame with `--glb_format morph` (exact but larger)<br>`frames/mesh_###.glb`: one mesh per frame, with `--save_frames` | `gaussians/frame_###.ply`: the 3D Gaussians of every frame |
| Deformation nodes | `nodes.npz` | `nodes.npz` |

`nodes.npz` holds the node positions `(T, K, 3)` and rotations `(T, K, 3, 3)` relative to the
reference pose, and the node indices `(K,)` among the vertices or Gaussians of the reference asset.

## Rendering

`animated.glb` plays in Blender and in any glTF viewer. To turn the outputs into videos,
`rendering/` has scripts for it, which the rest of the code does not need:

| | `render_mesh_pytorch3d.py` | `render_mesh_blender.py` | `render_gaussians.py` |
|---|---|---|---|
| Input | `animated.glb` | `animated.glb` | `gaussians/` |
| Result | Quick preview of the geometry, in mint clay | The mesh as it is, textures included (mint clay without) | The 3D Gaussians, on white |
| Needs | [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) | [Blender](https://www.blender.org/download/) >= 3.5, nothing to install in Python | gsplat (see [Installation](#installation)) |
| Command | `python rendering/render_mesh_pytorch3d.py --input output/kangaroo/animated.glb --output output/kangaroo/preview.mp4` | `blender -b -P rendering/render_mesh_blender.py -- --input output/kangaroo/animated.glb --output output/kangaroo/render.mp4` | `python rendering/render_gaussians.py --input output/camel/gaussians --output output/camel/render.mp4` |

All take `--azimuth`, `--elevation` and `--size`. Blender renders with Cycles, on GPU when
available (its first GPU render compiles kernels, for a few minutes).

## License

See [LICENSE](LICENSE).

## Acknowledgements

ActionMeshV2 builds upon the following open-source projects. We thank the authors for making
their work available:

| Project | Description |
|---------|-------------|
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | Image-to-3D mesh generation and mesh VAE |
| [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat) | Image-to-3D Gaussian generation and 3D Gaussian VAE ([TripoSplat-Training](https://github.com/runjie-yan/TripoSplat-Training) for its encoder) |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Self-supervised vision features |
| [Diffusers](https://github.com/huggingface/diffusers) | Diffusion model framework |
| [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | Background removal model |

## Citation

```bibtex
@article{ActionMeshV2,
  author = {Remy Sabathier and David Novotny and Niloy J. Mitra and Tom Monnier},
  title = {ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation},
  year = {2026},
}
```
