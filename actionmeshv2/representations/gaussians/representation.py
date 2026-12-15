# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""3D Gaussian representation, on TripoSplat (see ``representations/base.py``).

- Reference: 3D Gaussians given as a PLY file, scaled into the box, or generated from
  the first frame by TripoSplat (image-to-3DGS), then cleaned (``_clean``).
- Identity: points on the reference (its opaque centers) carrying DINOv3 and FLUX.2
  features lifted from renders of it (``features.py``), encoded by TripoSplat's VAE.
- Animated asset: no deformation. At every frame, the first one included, the
  identity is decoded at the frame's nodes by the coupler and the VAE decoder, then
  cleaned.

TripoSplat works in a Z-up frame (``vae_from_model``). Its code comes from two git
submodules, imported when the representation is created: TripoSplat (image-to-3DGS,
DINOv3, FLUX.2 VAE encoder) and TripoSplat-Training (the VAE).
"""

import importlib.util
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from actionmeshv2.nodes import farthest_point_sampling, fill_box, similarity_matrix
from actionmeshv2.representations.base import Animation, Reference, Representation
from actionmeshv2.representations.gaussians.features import DINO_CHANNELS, featurize
from actionmeshv2.representations.gaussians.gaussians import (
    Gaussians,
    load_ply,
    save_ply,
)
from PIL import Image
from safetensors.torch import load_file
from tensordict import TensorDict

THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party"
# Tokens of a TripoSplat latent (L), as the networks were trained with.
NUM_TOKENS = 8192
# Octree decoding of a latent into Gaussian positions, as TripoSplat's VAE recipe.
DECODED_POINTS = 8192
OCTREE_LEVEL = 8
DECODE_SEED = 0
# Frames decoded together; the octree sampling is seeded per decode, so this also
# fixes its samples.
FRAMES_PER_DECODE = 16
# Modules that TripoSplat-Training's VAE imports but never uses here: its point cloud
# files (utils3d, plyfile) and its own farthest point sampling (PyTorch3D), always
# replaced by ours (``_farthest_points``). Stand-ins take their place while the VAE is
# built and encodes.
UNUSED_MODULES = ("pytorch3d", "pytorch3d.ops", "utils3d", "plyfile")
# TripoSplat generates an asset seen from +X: in training, each asset was turned by a
# multiple of 90 degrees about the up axis to face its image's camera to within 45
# degrees. The asset frame of a generated asset turns it by 90 degrees, so that the
# video's view is its front (+Z), as for meshes (asset +Z is model +X).
GENERATED_MODEL_FROM_ASSET = (
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


@dataclass
class GaussiansConfig:
    """Settings of the 3D Gaussian representation (the defaults are the paper's)."""

    # A given asset is scaled into the [-box_extent, box_extent] box (the model frame);
    # a generated one keeps TripoSplat's frame (see GENERATED_MODEL_FROM_ASSET)
    box_extent: float = 0.95
    # Nodes and identity: the Gaussian centers at least this opaque, inside [-1, 1]
    point_min_opacity: float = 0.1
    # Identity
    num_surface_points: int = 32_768  # two point clouds of 16,384 (DINOv3, FLUX.2)
    num_views: int = 75  # renders whose features are lifted onto the points
    num_rigid_copies: int = 4  # P copies averaged into the identity
    copy_scale_range: tuple[float, float] = (0.9, 1.0)  # scale of each copy
    # Node sequence post-processing
    smoothing: float = 0.5  # temporal smoothing of the node positions (0: off)
    # Gaussians generated in Video → 4D (TripoSplat image-to-3DGS)
    image_to_3d_steps: int = 50
    image_to_3d_guidance: float = 8.0
    image_to_3d_shift: float = 3.0
    # Decoded Gaussians (generated reference, frames): those fainter than min_opacity
    # or larger than max_scale are removed, and, in frames, those farther from the
    # nodes than far_gap_factor times the largest gap between nodes
    min_opacity: float = 0.02
    max_scale: float = 0.5
    far_gap_factor: float = 3.0


@dataclass
class GaussiansReference(Reference):
    """The reference Gaussians (see ``Reference``; its points are the opaque centers).

    Attributes:
        gaussians: The reference Gaussians, in the model frame.
    """

    gaussians: Gaussians


@dataclass
class GaussiansAnimation(Animation):
    """Result of ``ActionMeshV2.animate`` with the 3D Gaussian representation (see
    ``Animation``).

    Attributes:
        frames: (T,) the Gaussians decoded at every frame.
    """

    frames: list[Gaussians]

    def save(self, output_dir: str) -> None:
        """Write ``nodes.npz`` and ``gaussians/frame_###.ply``."""
        self.save_nodes(output_dir)
        os.makedirs(os.path.join(output_dir, "gaussians"), exist_ok=True)
        for t, frame in enumerate(self.frames):
            save_ply(frame, os.path.join(output_dir, "gaussians", f"frame_{t:03d}.ply"))


class GaussiansRepresentation(Representation):
    """3D Gaussians, on TripoSplat (see the module docstring).

    Args:
        weights_dir, device, config, dtype, verbose, offload: See ``Representation``.
        triposplat_dir: Local TripoSplat weights (``VAST-AI/TripoSplat`` layout).
    """

    name = "gaussians"
    vae_from_model = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))  # to Z-up
    decodes_frames = True
    config: GaussiansConfig

    def __init__(
        self,
        weights_dir: str,
        triposplat_dir: str,
        device: torch.device,
        config: GaussiansConfig,
        dtype: torch.dtype,
        verbose: bool,
        offload: bool,
    ):
        super().__init__(weights_dir, device, config, dtype, verbose, offload)
        self.triposplat_dir = triposplat_dir
        self._triposplat, deg_models = _import_triposplat()
        self.encoder, self.decoder, self.decoder_gs = self._load_vae(deg_models)
        # TripoSplat's image encoders, in bfloat16 as in TripoSplat.
        self.dinov3 = self._triposplat.load_dinov3(
            self._weights("clip_vision/dino_v3_vit_h.safetensors"),
            self.idle_device,
            torch.bfloat16,
        )
        self.flux2_encoder = self._triposplat.load_vae_encoder(
            self._weights("vae/flux2-vae.safetensors"),
            self.idle_device,
            torch.bfloat16,
        )

    @property
    def identity_models(self) -> tuple[Any, ...]:
        """See ``Representation.identity_models``."""
        return self.decoupler, self.encoder, self.dinov3, self.flux2_encoder

    @property
    def coupling_models(self) -> tuple[Any, ...]:
        """See ``Representation.coupling_models``."""
        return self.coupler, self.decoder, self.decoder_gs

    def _weights(self, name: str) -> str:
        """Path of a TripoSplat weight file."""
        return os.path.join(self.triposplat_dir, name)

    def _load_vae(self, deg_models: ModuleType) -> tuple[Any, Any, Any]:
        """TripoSplat's VAE in float32: its encoder, octree decoder and Gaussian
        decoder, built by TripoSplat-Training."""
        # Importable after _import_triposplat().
        from deg.utils.hf_utils import (
            default_vae_config_path,
            load_config,
            select_model_state_dict,
        )

        states = {
            name: load_file(
                self._weights(f"vae/triposplat_vae_{name}_fp16.safetensors")
            )
            for name in ("encoder", "decoder")
        }
        models = {}
        with _stand_ins(*UNUSED_MODULES):
            for name, spec in load_config(default_vae_config_path())["models"].items():
                model = getattr(deg_models, spec["name"])(**spec["args"])
                # The decoder file holds both decoders.
                file = "encoder" if name == "encoder" else "decoder"
                model.load_state_dict(
                    select_model_state_dict(states[file], model_name=name), strict=True
                )
                models[name] = model.to(self.idle_device).eval()
        return models["encoder"], models["decoder"], models["decoder_gs"]

    # ------------------------------------------------------------------
    # Reference Gaussians, in the model frame
    # ------------------------------------------------------------------

    def load(self, asset: str | Gaussians) -> GaussiansReference:
        """Reference of given Gaussians or PLY file (see ``Representation.load``),
        scaled into the box by its opaque centers."""
        gaussians = load_ply(asset) if isinstance(asset, str) else asset
        gaussians = gaussians.to(self.device)
        opaque = gaussians.opacities >= self.config.point_min_opacity
        center, scale = fill_box(
            gaussians.positions[opaque].double().cpu(), self.config.box_extent
        )
        model_from_asset = similarity_matrix(center, scale)
        return self._reference(
            gaussians.transformed(model_from_asset), model_from_asset
        )

    @torch.no_grad()
    def generate(self, image: Image.Image, seed: int) -> GaussiansReference:
        """Reference Gaussians generated from an image by TripoSplat (see
        ``Representation.generate``), decoded by its VAE and cleaned, in TripoSplat's
        frame (``GENERATED_MODEL_FROM_ASSET``). TripoSplat removes the background of an
        image without transparency."""
        config, triposplat = self.config, self._triposplat
        flow_model, background_remover = self.image_to_3d
        models = (flow_model, background_remover, self.dinov3, self.flux2_encoder)
        with self._on_device(*models, self.decoder, self.decoder_gs):
            generator = torch.Generator(device=self.device).manual_seed(seed)
            condition = triposplat.encode_image(
                triposplat.preprocess_image(image, background_remover),
                self.dinov3,
                self.flux2_encoder,
                generator,
            )
            latent = triposplat.sample_latent(
                flow_model,
                condition,
                steps=config.image_to_3d_steps,
                guidance_scale=config.image_to_3d_guidance,
                shift=config.image_to_3d_shift,
                generator=generator,
            )["latent"]
            (gaussians,) = self.decode(latent.float())
            gaussians = self._clean(gaussians)
        model_from_asset = torch.tensor(GENERATED_MODEL_FROM_ASSET, dtype=torch.float64)
        return self._reference(gaussians, model_from_asset)

    def _load_image_to_3d(self) -> tuple[Any, Any]:
        """TripoSplat's flow model and background remover (BiRefNet), in float16 as in
        TripoSplat."""
        return (
            self._triposplat.load_flow_model(
                self._weights("diffusion_models/triposplat_fp16.safetensors"),
                self.idle_device,
                torch.float16,
            ),
            self._triposplat.load_rmbg(
                self._weights("background_removal/birefnet.safetensors"),
                self.idle_device,
                torch.float16,
            ),
        )

    def _reference(
        self, gaussians: Gaussians, model_from_asset: torch.Tensor
    ) -> GaussiansReference:
        """The reference of Gaussians in the model frame: its points are the centers
        at least ``point_min_opacity`` opaque, inside [-1, 1]."""
        keep = gaussians.opacities >= self.config.point_min_opacity
        keep &= (gaussians.positions.abs() <= 1.0).all(dim=-1)
        indices = keep.nonzero()[:, 0]
        return GaussiansReference(
            points=gaussians.positions[indices].float(),
            asset_indices=indices.cpu().numpy(),
            model_from_asset=model_from_asset,
            gaussians=gaussians,
        )

    # ------------------------------------------------------------------
    # Decoupling: TripoSplat latents of the identity
    # ------------------------------------------------------------------

    def sample_surface(
        self, reference: GaussiansReference, num_points: int, seed: int
    ) -> torch.Tensor:
        """(N, 6 + 1280 + 32) points among the reference's opaque centers, with radial
        normals, DINOv3 and FLUX.2 features (see ``features.py``)."""
        return featurize(
            reference.gaussians,
            reference.points,
            num_points,
            self.config.num_views,
            seed,
            self.dinov3,
            self.flux2_encoder,
            torch.tensor(self.vae_from_model),
        )

    @torch.no_grad()
    def encode(
        self, surfaces: torch.Tensor, group_size: int, seed: int
    ) -> torch.Tensor:
        """(B, L, 16) TripoSplat latents (posterior means) of (B, N, 6 + 1280 + 32)
        surfaces (see ``Representation.encode``). As in training, the first half of
        the points carries the DINOv3 features and the second half the FLUX.2 ones;
        the L query points are picked by FPS on the first half (``seed`` is unused)."""
        half = surfaces.shape[1] // 2
        # TripoSplat's VAE works in the [0, 1] cube.
        cube = (surfaces[..., :3].float() * 0.5 + 0.5).clamp(0, 1)
        features = surfaces[..., 6:].float()
        indices = farthest_point_sampling(cube[::group_size, :half], NUM_TOKENS)
        ops = _farthest_points(indices.repeat_interleave(group_size, dim=0))
        clouds = {
            "points": cube[:, :half],
            "features": features[:, :half, :DINO_CHANNELS],
            "points2": cube[:, half:],
            "features2": features[:, half:, DINO_CHANNELS:],
        }
        condition = TensorDict(
            {name: value.contiguous() for name, value in clouds.items()},
            batch_size=[surfaces.shape[0]],
            device=self.device,
        )
        with (
            _stand_ins(*UNUSED_MODULES, provided={"pytorch3d.ops": ops}),
            torch.autocast(self.device.type, enabled=False),
        ):
            _, mean, _ = self.encoder(
                cond=condition,
                q_token_length=NUM_TOKENS,
                sample_posterior=False,
                return_raw=True,
            )
        return mean

    # ------------------------------------------------------------------
    # Coupling: the identity decoded in new Gaussians
    # ------------------------------------------------------------------

    @torch.no_grad()
    def couple(
        self,
        identity: torch.Tensor,
        positions: torch.Tensor,
        rotations: torch.Tensor,
        asset_from_model: torch.Tensor,
    ) -> list[Gaussians]:
        """Gaussians of the identity in the poses (see ``Representation.couple``), on
        the CPU. Each pose is decoded at its nodes moved to their box center, as the
        coupler and the VAE are not translation-equivariant (a pose far from the
        origin decodes with a ghost copy); its Gaussians are moved back, then
        cleaned."""
        centers = (positions.amin(dim=1) + positions.amax(dim=1)) / 2
        latents = self._coupled_latents(
            identity, positions - centers[:, None], rotations
        )
        frames = []
        for gaussians, center, nodes in zip(self.decode(latents), centers, positions):
            shift = torch.eye(4, dtype=torch.float64)
            shift[:3, 3] = center.double().cpu()
            gaussians = self._clean(gaussians.transformed(shift), nodes)
            frames.append(gaussians.transformed(asset_from_model).to("cpu"))
        return frames

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> list[Gaussians]:
        """One set of Gaussians per (L, 16) latent of (B, L, 16) ``latents``, in the
        model frame, by TripoSplat's VAE decoder (its octree sampling seeded for the
        call)."""
        latents = latents.float()
        cuda = self.device.type == "cuda"
        with torch.autocast(self.device.type, enabled=False):
            sampled = self._sample_positions(latents)
            attributes = self.decoder_gs(x=sampled, cond=latents)
            # TripoSplat-Training builds its Gaussians on the current CUDA device.
            with torch.cuda.device(self.device) if cuda else nullcontext():
                decoded = self.decoder_gs.to_representation(sampled, attributes)
        model_from_vae = torch.eye(4, dtype=torch.float64)
        model_from_vae[:3, :3] = torch.tensor(self.vae_from_model).T
        # TripoSplat-Training's Gaussians are in [-0.5, 0.5] coordinates.
        return [
            Gaussians(
                g.get_xyz * 2,
                g.get_rotation,
                g.get_scaling * 2,
                g.get_opacity[:, 0],
                g.get_features,
            ).transformed(model_from_vae)
            for g in decoded
        ]

    def _sample_positions(self, latents: torch.Tensor) -> Any:
        """Octree samples of the Gaussian positions of (B, L, 16) latents, seeded by
        ``DECODE_SEED`` for the call (the global random state is restored after)."""
        cuda = self.device.type == "cuda"
        with torch.random.fork_rng(devices=[self.device] if cuda else []):
            torch.random.default_generator.manual_seed(DECODE_SEED)
            if cuda:
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(DECODE_SEED)
            return type(self.decoder).sample(
                self.decoder,
                latents,
                num_points=DECODED_POINTS,
                level=OCTREE_LEVEL,
                temperature=1.0,
                algo="systematic",
            )

    def _clean(
        self, gaussians: Gaussians, nodes: torch.Tensor | None = None
    ) -> Gaussians:
        """The Gaussians without those fainter than ``min_opacity`` or larger than
        ``max_scale`` and, given (K, 3) ``nodes``, those farther from the nodes than
        ``far_gap_factor`` times the largest gap between nodes."""
        config = self.config
        keep = gaussians.opacities >= config.min_opacity
        keep &= gaussians.scales.amax(dim=-1) <= config.max_scale
        if nodes is not None:
            nodes = nodes.to(gaussians.positions)
            gaps = torch.cdist(nodes, nodes).fill_diagonal_(float("inf")).amin(dim=1)
            distances = torch.cdist(gaussians.positions, nodes).amin(dim=1)
            keep &= distances <= config.far_gap_factor * gaps.max()
        if not keep.any():
            raise ValueError("cleaning would remove every Gaussian")
        return gaussians if keep.all() else gaussians.subset(keep)

    # ------------------------------------------------------------------
    # Animated Gaussians, in the frame of the input asset
    # ------------------------------------------------------------------

    def animate(
        self,
        reference: GaussiansReference,
        node_indices: torch.Tensor,
        positions: torch.Tensor,
        rotations: torch.Tensor,
        animation: Animation,
    ) -> GaussiansAnimation:
        """The identity decoded at every frame's nodes (see ``Representation.animate``;
        Gaussians are not deformed, so ``node_indices`` is not used),
        ``FRAMES_PER_DECODE`` frames at a time."""
        asset_from_model = torch.linalg.inv(reference.model_from_asset)
        identity = animation.identity.to(self.device)
        frames = []
        with self._on_device(*self.coupling_models):
            for start in range(0, len(positions), FRAMES_PER_DECODE):
                chunk = slice(start, start + FRAMES_PER_DECODE)
                frames += self.couple(
                    identity, positions[chunk], rotations[chunk], asset_from_model
                )
        return GaussiansAnimation(**vars(animation), frames=frames)


# ----------------------------------------------------------------------
# TripoSplat's code (git submodules)
# ----------------------------------------------------------------------


def _import_triposplat() -> tuple[ModuleType, ModuleType]:
    """TripoSplat's ``triposplat`` module and TripoSplat-Training's VAE models
    (``deg.models``), from the submodules in ``third_party/`` or the Python path."""
    triposplat_dir = THIRD_PARTY / "TripoSplat"
    if triposplat_dir.is_dir() and str(triposplat_dir) not in sys.path:
        sys.path.insert(0, str(triposplat_dir))
    try:
        import triposplat
    except ImportError as error:
        raise ImportError(
            "TripoSplat not found: git submodule update --init --recursive"
        ) from error

    if "deg" not in sys.modules:
        # Registered as a namespace package, without running deg/__init__.py, which
        # imports TripoSplat-Training's trainers.
        deg = ModuleType("deg")
        deg.__path__ = _deg_paths()
        sys.modules["deg"] = deg
    # deg reads its attention backend when its attention module is first imported.
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    from deg import models

    return triposplat, models


def _farthest_points(indices: torch.Tensor) -> ModuleType:
    """A ``pytorch3d.ops`` stand-in whose ``sample_farthest_points`` gives the points
    at the (B, K) ``indices``: TripoSplat-Training's encoder picks its query points
    with it, so they are those of our farthest point sampling."""
    module = ModuleType("pytorch3d.ops")

    def sample_farthest_points(
        points: torch.Tensor,
        K: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if K != indices.shape[1]:
            raise ValueError(f"{indices.shape[1]} query points prepared, {K} asked")
        index = indices[..., None].expand(-1, -1, points.shape[-1])
        return points.gather(1, index), indices

    module.sample_farthest_points = sample_farthest_points
    return module


def _deg_paths() -> list[str]:
    """Folder of TripoSplat-Training's ``deg`` package: the submodule's, or one on the
    Python path."""
    local = THIRD_PARTY / "TripoSplat-Training" / "deg"
    if local.is_dir():
        return [str(local)]
    spec = importlib.util.find_spec("deg")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(
            "TripoSplat-Training not found: git submodule update --init --recursive"
        )
    return list(spec.submodule_search_locations)


class _Unavailable(ModuleType):
    """Stand-in for a module ActionMeshV2 never uses: its attributes are stand-ins too,
    and calling one raises."""

    def __getattr__(self, name: str) -> "_Unavailable":
        if name.startswith("__"):
            raise AttributeError(name)
        return _Unavailable(f"{self.__name__}.{name}")

    def __call__(self, *args: object, **kwargs: object) -> None:
        raise RuntimeError(
            f"{self.__name__} is not available: ActionMeshV2 does not use it"
        )


@contextmanager
def _stand_ins(
    *names: str, provided: dict[str, ModuleType] | None = None
) -> Iterator[None]:
    """Within the block, importing the modules ``names`` gives stand-ins
    (``_Unavailable``), or the modules ``provided`` for those it maps;
    ``sys.modules`` is restored after it."""
    modules = {name: _Unavailable(name) for name in names} | (provided or {})
    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
