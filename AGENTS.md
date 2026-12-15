# AGENTS.md

Instructions for AI coding agents working in this repository. People should start
with [README.md](README.md).

## What this is

Inference code of **ActionMeshV2**: animate a 3D asset so that it follows the motion of
a video. Assets are meshes or 3D Gaussians (`--representation`). It factorizes an
asset into a fixed **identity** and a **pose** given by K = 128 deformation nodes on its
surface; the motion diffusion model generates the pose of every frame from the video.
There are three modes, described below, and a 3D Gaussian variant.

Use the paper's terms in code, docs and messages:

| Paper | Code |
|-------|------|
| deformation nodes (K = 128) | `nodes`, `node_positions`, `node_rotations` (`nodes.py`) |
| identity Id* | `identity` (`models/factorization.py`) |
| decoupler / coupler | `Decoupler`, `Coupler` (`models/factorization.py`) |
| motion diffusion model | `MotionDiffusionModel` (`models/motion_diffusion.py`) |
| reference pose A* | `nodes_ref` (frame 0) |
| mesh deformation (ARAP-densified skinning by M = 1,024 joints: the K nodes and more) | `MeshDeformation`, `Skinning` (`representations/mesh/deformation.py`) |

## Setup

```bash
git submodule update --init --recursive    # third_party/: TripoSG, TripoSplat, TripoSplat-Training
# PyTorch >= 2.4 and torchvision for the machine's CUDA version first (https://pytorch.org)
pip install -r requirements.txt
pip install -e .
pip install diso --no-build-isolation      # only for Video → 4D and coupled decodes
pip install gsplat --no-binary gsplat --no-build-isolation  # 3D Gaussians only, compiled
```

You need an NVIDIA GPU with about 16 GB for {Video + 3D} → 4D and 24 GB for Video → 4D
(30 GB with 3D Gaussians).
Weights download from Hugging Face on first use (`facebook/ActionMeshV2`,
`facebook/dinov2-large`, `VAST-AI/TripoSG` for meshes or `VAST-AI/TripoSplat` for 3D
Gaussians, and `briaai/RMBG-1.4` with `--remove_background`) into the Hugging Face
cache, or into `--local_dir`.
`--weights`, `--dinov2`, `--triposg`, `--triposplat` and `--rmbg` also take local folders; `--device`
picks the GPU (default `cuda`, e.g. `cuda:1`).
`ActionMeshV2.from_pretrained(**overrides)` takes any `ActionMeshV2Config` field, e.g.
`video_batch_size=4`; the mesh settings are a nested `MeshConfig`, e.g.
`mesh=MeshConfig(deformation=MeshDeformation(frames_per_batch=4))`, and the 3D Gaussian
settings a `GaussiansConfig` (`gaussians=GaussiansConfig(...)`).
Models load when first needed; `amv2.load_models(generate=..., couple=...)` loads them
now, so that stage times exclude loading (the command-line script calls it).
`--low_vram` (`low_vram=True`): the models wait on the CPU, each moved to the GPU only for
the stages that use it (`models.layers.on_device`); same results, slower.

## Modes

### {Video + 3D} → 4D: animate a given mesh

```bash
python inference/video_to_4d.py --input video.mp4 --asset mesh.glb --output output/
```
```python
from actionmeshv2.pipeline import ActionMeshV2
from actionmeshv2.video import load_frames, preprocess_frames

amv2 = ActionMeshV2.from_pretrained()
frames = preprocess_frames(load_frames("video.mp4"))
animation = amv2.animate(frames, asset="mesh.glb")
animation.save("output/", fps=24)
```

- Input: one mesh (GLB keeps its materials and textures exactly; other formats go
  through trimesh), Y-up, posed as the first frame of the video (`--start_frame`
  picks it).
- Steps: weld the mesh, decouple it into identity + nodes, generate the node
  sequence, solve the skinning by the joints on the welded mesh (`MeshDeformation`)
  and apply it to the input mesh.
- Output: `animated.glb` is the input GLB, its vertices, faces and UVs unchanged,
  plus the animation: by default a glTF skin with 1,024 joints, the 128 deformation
  nodes and 896 more (up to 4 per vertex), or one morph target per frame
  (`--glb_format morph`, exact); frame 0 equals the input. `nodes.npz`: node
  positions (T, K, 3), rotations (T, K, 3, 3) relative to the reference, their
  vertex indices (K,). Optional: `--save_frames` (one mesh per frame).
- No diso needed.

### Video → 4D: generate the mesh, then animate it

```bash
python inference/video_to_4d.py --input video.mp4 --output output/
```

- TripoSG generates the reference mesh from the first frame (`--seed`), cleaned
  and decimated to 100K faces (`MeshConfig.face_decimation`), untextured; then
  as above.
- Needs diso (mesh extraction). The generated mesh depends on the seed: with fused
  parts, try another seed.

### Decouple / couple: pose a mesh by its nodes

The factorization on its own: decouple a mesh into identity + reference nodes, move
the nodes, and couple the identity with the new poses to decode the mesh in them.

**The nodes belong to the mesh they were decoupled from.** Node k is a vertex of
that mesh (`node_indices[k]`, picked by farthest point sampling on it), and the
identity was extracted along these nodes. A pose is a position (and rotation) for
each of these K nodes, so it is only meaningful with the identity of the same
decoupling: node k of one mesh has no counterpart in another mesh. Poses, identities
and `nodes.npz` files cannot be moved from one mesh to another (no motion transfer);
to animate another mesh, decouple it, or run `video_to_4d.py --asset` on it.

```python
factorization = amv2.decouple("mesh.glb")      # identity (L, 64), node_positions (K, 3), node_indices (K,)
positions = factorization.node_positions.copy()
positions[some_nodes] += offset                # any new pose, in the frame of the mesh
meshes = amv2.couple(factorization, positions[None], rotations=None)  # (T, K, 3), (T, K, 3, 3) or identity
```

- Couple decodes a new mesh with the TripoSG VAE (new topology, no UVs or textures),
  unlike {Video + 3D} → 4D, which deforms the input mesh. Rotations are relative to
  the reference pose. Needs diso.
- The poses of an animation of the same mesh can be coupled too (`nodes.npz` of a
  `video_to_4d.py --asset` run): its `vertex_indices` must equal
  `factorization.node_indices`. They differ for a Video → 4D run (its generated mesh is
  not welded) and, on meshes of more than 20,480 vertices, with another seed.

### 3D Gaussians

```bash
python inference/video_to_4d.py --input video.mp4 --representation gaussians --output output/
python inference/video_to_4d.py --input video.mp4 --representation gaussians --asset asset.ply --output output/
```

- Reference: generated from the first frame by TripoSplat (the model frame is
  TripoSplat's, where the video's view is +X; the asset frame turns it to +Z, as for
  meshes), or a 3DGS PLY file, Y-up, posed as the first frame. Nodes are picked among
  the opaque Gaussian centers.
- Identity: points carrying DINOv3 and FLUX.2 features lifted from 75 renders of the
  reference (`representations/gaussians/features.py`), encoded by TripoSplat's VAE.
- No deformation: every frame, the first included, is decoded by the coupler and
  TripoSplat's VAE at the frame's nodes (recentred), then cleaned.
- Output: `nodes.npz`, `gaussians/frame_###.ply`; render with
  `rendering/render_gaussians.py`.
- TripoSplat and TripoSplat-Training are git submodules, imported by
  `representations/gaussians/representation.py` (`_import_triposplat`). Their
  PyTorch3D, utils3d and plyfile imports get stand-ins (`_stand_ins`): never install or
  call them.

### Video input (both video modes)

- A video file or a folder of frames (sorted by name); at least 16 frames.
  `--start_frame`, `--stride`, `--max_frames` select frames.
- Frames with alpha are cropped around the subject. Frames without alpha should show
  the subject on white. Real videos: extract the subject beforehand (e.g. SAM 2);
  `--remove_background` (RMBG-1.4) only removes simple, flat backgrounds.
- `--fps` sets the playback rate of the GLB (default: the video's).

## Code map

| Path | Content |
|------|---------|
| `actionmeshv2/pipeline.py` | `ActionMeshV2Config` (shared settings), `ActionMeshV2` (`animate`, `decouple`, `couple`), the same for every representation |
| `actionmeshv2/models/` | the networks: `factorization.py`, `motion_diffusion.py`, `flow.py` (sampling), `layers.py` (blocks, weight loading) |
| `actionmeshv2/nodes.py` | node packing (6D rotations), selection (farthest point sampling), smoothing |
| `actionmeshv2/video.py` | frame loading and preprocessing |
| `actionmeshv2/representations/base.py` | `Representation` (what the pipeline calls), `Reference`, `Animation` (node outputs, `nodes.npz`) |
| `actionmeshv2/representations/mesh/representation.py` | `MeshRepresentation` (TripoSG: reference mesh, VAE, coupled decodes, mesh cleaning), `MeshConfig`, `MeshAnimation` |
| `actionmeshv2/representations/mesh/deformation.py` | `MeshDeformation`: ARAP densification + linear blend skinning |
| `actionmeshv2/representations/mesh/welding.py` | weld the input mesh into one surface for the deformation |
| `actionmeshv2/representations/mesh/export.py` | the animated GLB (skin or morph targets) and its reader |
| `actionmeshv2/representations/gaussians/representation.py` | `GaussiansRepresentation` (TripoSplat: reference Gaussians, VAE, coupled decodes, cleaning), `GaussiansConfig`, `GaussiansAnimation` |
| `actionmeshv2/representations/gaussians/features.py` | image features lifted onto Gaussians (renders, DINOv3, FLUX.2): the VAE input |
| `actionmeshv2/representations/gaussians/gaussians.py` | `Gaussians` (container), PLY files, gsplat rasterization |
| `inference/video_to_4d.py` | the command-line script (both video modes) |
| `rendering/` | optional videos: `render_mesh_pytorch3d.py`, `render_gaussians.py`, `render_mesh_blender.py` (Blender) |
| `third_party/` | git submodules: TripoSG, TripoSplat, TripoSplat-Training |

New settings go in `ActionMeshV2Config`, or in `MeshConfig` / `GaussiansConfig` when only
one representation uses them (no config files). What is specific to a representation goes
in `representations/`; the pipeline stays the same for every representation. Prefer
extending an existing module to adding a file.

## Rules

- The reference is always frame 0, and a mesh animation at frame 0 must equal the input
  asset (to ~1e-6). 3D Gaussians are decoded at every frame, frame 0 included.
- {Video + 3D} → 4D never decimates, remeshes or reorders the input: `animated.glb`
  is the input GLB plus the animation (skin or morph targets). Welding is internal only. Only the mesh
  generated in Video → 4D is decimated (100K faces).
- The motion diffusion model runs in float32 (bf16 makes the nodes jitter);
  `motion_dtype=torch.bfloat16` (off by default) runs only its attentions under bf16
  autocast, its feed-forwards, residual stream, skips and embeddings staying float32
  (~40% faster, no added jitter). The decoupler, coupler and video encoder run under
  bf16 autocast. The mesh deformation runs without TF32 (`_no_tf32`).
- The `ActionMeshV2Config`, `MeshConfig` and `GaussiansConfig` defaults are the paper's. Do not change them to fix one example;
  pass an override instead.
- Keep the core light: pip packages only (`requirements.txt`), PyTorch3D in `rendering/`
  only. Do not add a dependency without a clear need.
- Imports go at the top of each module. Only four are imported where they are used:
  diso and gsplat, compiled against PyTorch and installed apart (diso for Video → 4D and
  coupled mesh decodes, also through TripoSG's `inference_utils` and image-to-3D
  pipeline, which import it; gsplat for 3D Gaussians), and TripoSplat's `triposplat` and
  `deg`, importable only after `_import_triposplat()`.
- Deformation nodes, poses and identities belong to the mesh they were decoupled
  from; never pair the identity of one mesh with the nodes or poses of another.
- Do not edit `third_party/`; wrap TripoSG in `representations/mesh/representation.py`,
  TripoSplat and TripoSplat-Training in `representations/gaussians/representation.py`.
- Do not rename network modules or parameters: the Hugging Face weights load by name
  with strict checking.
- The device is chosen once: `ActionMeshV2(device=...)` / `from_pretrained(device=...)`
  / `--device` (default `"cuda"`). Everything else follows it or the tensors' device
  (`torch.autocast(x.device.type, ...)`): no other `"cuda"` or `.cuda()` in
  `actionmeshv2/`.
- Every model call runs inside `on_device` (low-VRAM mode): a representation's models in
  `identity_models` / `coupling_models` or its own `_on_device` block, the motion model and
  the video encoder in the pipeline's. A new model must be added there.
- Coordinates are Y-up (glTF). Outputs are in the frame of the input asset; the
  models work in the model frame (the reference scaled into [-0.95, 0.95]).
- Given the same environment, the same `--seed` must give identical outputs.
- Style: docstrings with tensor shapes, type hints, short functions, the terms above.

## Checking a change

There is no test suite. Run a short example and check what your change could break:

```bash
python inference/video_to_4d.py --input assets/examples/kangaroo.mp4 \
    --asset assets/examples/kangaroo.glb --max_frames 16 --output /tmp/check
```

```python
import numpy as np, trimesh
from actionmeshv2.representations.mesh.export import load_animated_glb
vertices, _, _ = load_animated_glb(open("/tmp/check/animated.glb", "rb").read())
asset = trimesh.load("assets/examples/kangaroo.glb", force="mesh", process=False)
print(np.abs(vertices[0] - asset.vertices).max())  # frame 0 = the asset: ~1e-7
```

- Refactors that should not change results: run before and after with the same
  seed, and check that `nodes.npz` and `animated.glb` are byte-identical.
- Changes to `representations/mesh/representation.py`, or to generation: also run Video → 4D (drop
  `--asset`).
- Changes to `representations/gaussians/` (or shared code): also run
  `--representation gaussians`, and render the frames (`render_gaussians.py`).
- Changes to `rendering/`: render a short clip and look at a few frames.

## Known issues

| Symptom | Fix |
|---------|-----|
| `No module named 'diso'` | Needed for Video → 4D and coupled decodes only: `pip install diso --no-build-isolation`. |
| diso fails to build | It compiles CUDA code against the installed PyTorch: the CUDA toolkit (`nvcc`) must match `torch.version.cuda`. If compiler detection fails, set `CC=gcc CXX=g++`. |
| `ValueError: infer_schema(func): Parameter q has unsupported type` on import | diffusers 0.37+ with PyTorch 2.4: `pip install "diffusers<0.37"` (as pinned). |
| `libxcb.so.1: cannot open shared object file` | `opencv-python` was installed instead of `opencv-python-headless`: uninstall it and install the headless one. |
| Out of GPU memory | `--low_vram` (`low_vram=True`): models on the GPU only while used. Most of the memory is the models, so lowering `video_batch_size` and `MeshDeformation.frames_per_batch` (both 16) helps little. |
| `the GLB must have exactly one mesh with one primitive` | Merge the asset into one mesh first. |
| `the GLB's mesh node (or a parent node) has a transform` | Apply the transforms to the mesh first (in Blender: Object > Apply > All Transforms). |
| Wrong motion with `--asset` | The mesh must be Y-up and posed as the first frame of the video (use `--start_frame`). |
| Fused parts in a generated mesh (e.g. legs) | It comes from the TripoSG reference: try another `--seed`. |
| `TripoSplat not found` / `TripoSplat-Training not found` | `git submodule update --init --recursive`. |
| gsplat compiles on first use, or fails to | Install it compiled against your PyTorch: `pip install gsplat --no-binary gsplat --no-build-isolation`, with the CUDA toolkit of `torch.version.cuda`. |
| Blender: the first render is very slow | Cycles compiles its GPU kernels once (minutes), then reuses them. |
