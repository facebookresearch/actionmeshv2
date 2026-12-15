# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""What the pipeline needs from a representation of 3D assets (meshes; 3D Gaussians
later).

The pipeline (``pipeline.py``) handles what every representation shares, in the model
frame: the deformation nodes, the identity, the video features and the node sequence. A
``Representation`` handles its own assets: the reference (a given asset, or one
generated from the first frame), its VAE (surface sampling and encoding, for the
identity), its decoupler and coupler, the animated asset built from the node sequence,
coupled decodes, and their outputs.
"""

import os
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from actionmeshv2.models.factorization import Coupler, Decoupler, rigid_copies
from actionmeshv2.models.layers import on_device
from actionmeshv2.nodes import pack_nodes
from PIL import Image

# Playback rate when none is known (frames without a video rate, or a single frame):
# the usual rate of videos and animations.
DEFAULT_FPS = 24.0


@dataclass
class Reference:
    """The reference asset (frame 0), as the pipeline sees it.

    Attributes:
        points: (N, 3) float32 points the nodes are selected from, in the model frame,
            on the device.
        asset_indices: (N,) index of each point in the input asset (a vertex of a
            mesh), reported as the node indices.
        model_from_asset: (4, 4) float64 similarity from the asset frame to the model
            frame.
    """

    points: torch.Tensor
    asset_indices: np.ndarray
    model_from_asset: torch.Tensor


@dataclass
class Animation:
    """Result of ``ActionMeshV2.animate``, in the frame of the input asset: the node
    sequence and the identity. Each representation's subclass adds its animated asset,
    and a ``save`` that writes it with ``nodes.npz``.

    Attributes:
        node_positions: (T, K, 3) node positions.
        node_rotations: (T, K, 3, 3) node rotations, relative to the reference pose.
        node_indices: (K,) elements of the input asset carrying the reference nodes.
        identity: (L, 64) identity of the asset, on the CPU.
    """

    node_positions: np.ndarray
    node_rotations: np.ndarray
    node_indices: np.ndarray
    identity: torch.Tensor

    def save_nodes(self, output_dir: str) -> None:
        """Write ``nodes.npz``."""
        os.makedirs(output_dir, exist_ok=True)
        np.savez(
            os.path.join(output_dir, "nodes.npz"),
            positions=self.node_positions,
            rotations=self.node_rotations,
            vertex_indices=self.node_indices,
        )


class Representation(ABC):
    """A representation of 3D assets: its decoupler and coupler, and everything specific
    to its assets (see the module docstring).

    Args:
        weights_dir: ActionMeshV2 weights, with the decoupler and the coupler in
            ``<weights_dir>/<name>/``.
        device: Device of the models.
        config: The representation's settings, with ``num_surface_points``,
            ``num_rigid_copies`` and ``copy_scale_range`` (identity) and ``smoothing``
            (node sequence).
        dtype: Autocast dtype of the decoupler and the coupler.
        verbose: Log details and show progress bars.
        offload: Low-VRAM mode: the models wait on the CPU (see ``on_device``).
    """

    name: str  # weights subfolder, and the motion diffusion model's identity map
    # (3, 3) rotation from the model frame (Y-up) to the frame of the VAE, decoupler
    # and coupler; None: the same frame.
    vae_from_model: tuple[tuple[float, ...], ...] | None = None
    # Whether ``animate`` decodes every frame with the coupler (3D Gaussians).
    decodes_frames: bool = False

    def __init__(
        self,
        weights_dir: str,
        device: torch.device,
        config: Any,
        dtype: torch.dtype,
        verbose: bool,
        offload: bool,
    ):
        self.weights_dir = weights_dir
        self.device = device
        self.config = config
        self.dtype = dtype
        self.verbose = verbose
        self.offload = offload
        # Where the models wait between uses.
        self.idle_device = torch.device("cpu") if offload else device
        self.decoupler = Decoupler.load(
            os.path.join(weights_dir, self.name, "decoupler"), device
        ).to(self.idle_device)
        self._coupler: Coupler | None = None  # loaded on first use
        self._image_to_3d: Any = None  # loaded on first use

    # ------------------------------------------------------------------
    # The reference asset, in the model frame
    # ------------------------------------------------------------------

    @abstractmethod
    def load(self, asset: Any) -> Reference:
        """Reference of a given asset (an object or a file), in the model frame. Raises a
        ``ValueError`` if the asset's animation could not be saved, rather than failing
        at the end of the run."""

    @abstractmethod
    def generate(self, image: Image.Image, seed: int) -> Reference:
        """Reference generated from an image (the first frame) by the representation's
        image-to-3D model, in the model frame."""

    @property
    def image_to_3d(self) -> Any:
        """The image-to-3D models of ``generate``, loaded on first use."""
        if self._image_to_3d is None:
            self._image_to_3d = self._load_image_to_3d()
        return self._image_to_3d

    @abstractmethod
    def _load_image_to_3d(self) -> Any:
        """The image-to-3D models of ``generate``."""

    # ------------------------------------------------------------------
    # Decoupling: VAE latents of the reference, from which the identity is extracted
    # ------------------------------------------------------------------

    def extract_identity(
        self, reference: Reference, node_positions: torch.Tensor, seed: int
    ) -> torch.Tensor:
        """(L, 64) identity of the reference (paper, eq. 4): the decoupler output
        averaged over P rigid copies (``rigid_copies``), encoded together so that they
        share their VAE query points (synchronized encoding).

        Args:
            reference: The reference.
            node_positions: (K, 3) reference node positions, in the model frame.
            seed: Seed of the surface sampling, the rigid motions and the VAE query
                points.
        """
        config = self.config
        with self._on_device(*self.identity_models):
            surface = self.sample_surface(reference, config.num_surface_points, seed)
            surfaces, positions, rotations = rigid_copies(
                surface,
                node_positions,
                config.num_rigid_copies,
                config.copy_scale_range,
                seed,
            )
            latents = self.encode(self._to_vae(surfaces), config.num_rigid_copies, seed)
            nodes = self._vae_nodes(
                positions, rotations[:, None].expand(-1, positions.shape[1], -1, -1)
            )
            with torch.autocast(self.device.type, dtype=self.dtype):
                identities = self.decoupler(latents, nodes).float()
            return self.decoupler.normalize(identities.mean(dim=0))

    @abstractmethod
    def sample_surface(
        self, reference: Reference, num_points: int, seed: int
    ) -> torch.Tensor:
        """(N, C) points sampled on the reference's surface (N = ``num_points``), in the
        model frame: positions, normals, then any features: the VAE input."""

    @abstractmethod
    def encode(
        self, surfaces: torch.Tensor, group_size: int, seed: int
    ) -> torch.Tensor:
        """(B, L, D) VAE latents of (B, N, C) surfaces, in the VAE's frame. Each group
        of ``group_size`` consecutive surfaces (posed copies of one asset) is encoded
        from the same L query points, so that latent token l matches across the
        copies."""

    # ------------------------------------------------------------------
    # Coupling: the identity decoded in new poses
    # ------------------------------------------------------------------

    @abstractmethod
    def couple(
        self,
        identity: torch.Tensor,
        positions: torch.Tensor,
        rotations: torch.Tensor,
        asset_from_model: torch.Tensor,
    ) -> list[Any]:
        """The identity decoded in new poses of its nodes.

        Args:
            identity: (L, 64) identity.
            positions: (T, K, 3) node positions, in the model frame.
            rotations: (T, K, 3, 3) node rotations, relative to the reference pose.
            asset_from_model: (4, 4) map from the model frame to the asset frame.

        Returns:
            (T,) decoded assets, in the asset frame.
        """

    @property
    def coupler(self) -> Coupler:
        """The coupler, loaded on first use (only coupled decodes need it)."""
        if self._coupler is None:
            self._coupler = Coupler.load(
                os.path.join(self.weights_dir, self.name, "coupler"), self.device
            ).to(self.idle_device)
        return self._coupler

    @property
    @abstractmethod
    def identity_models(self) -> tuple[Any, ...]:
        """The models of ``extract_identity``: the decoupler, the VAE encoder and any
        feature extractor."""

    @property
    @abstractmethod
    def coupling_models(self) -> tuple[Any, ...]:
        """The models of ``couple``: the coupler and the VAE decoder."""

    def _on_device(self, *models: Any) -> AbstractContextManager[None]:
        """``models`` on the device within the block (see ``on_device``)."""
        return on_device(self.device, models, self.offload)

    def _coupled_latents(
        self, identity: torch.Tensor, positions: torch.Tensor, rotations: torch.Tensor
    ) -> torch.Tensor:
        """(T, L, D) VAE latents of the (L, 64) identity in (T, K) poses (model frame)."""
        with torch.autocast(self.device.type, dtype=self.dtype):
            latents = self.coupler(
                identity[None], self._vae_nodes(positions, rotations)[None]
            ).float()
        return latents[0]

    def _to_vae(self, surfaces: torch.Tensor) -> torch.Tensor:
        """(..., C) surfaces (positions, normals, features) in the VAE's frame."""
        if self.vae_from_model is None:
            return surfaces
        rotation = torch.tensor(self.vae_from_model, device=surfaces.device)
        xyz, normals = surfaces[..., :3] @ rotation.T, surfaces[..., 3:6] @ rotation.T
        return torch.cat([xyz, normals, surfaces[..., 6:]], dim=-1)

    def _vae_nodes(
        self, positions: torch.Tensor, rotations: torch.Tensor
    ) -> torch.Tensor:
        """(..., K, 9) packed nodes in the VAE's frame, from (..., K, 3) positions and
        (..., K, 3, 3) rotations in the model frame."""
        if self.vae_from_model is not None:
            rotation = torch.tensor(self.vae_from_model, device=positions.device)
            positions = positions @ rotation.T
            rotations = rotation @ rotations @ rotation.T
        return pack_nodes(positions, rotations)

    # ------------------------------------------------------------------
    # The animated asset, in the frame of the input asset
    # ------------------------------------------------------------------

    @abstractmethod
    def animate(
        self,
        reference: Reference,
        node_indices: torch.Tensor,
        positions: torch.Tensor,
        rotations: torch.Tensor,
        animation: Animation,
    ) -> Animation:
        """The input asset animated by the node sequence.

        Args:
            reference: The reference (``load`` or ``generate``).
            node_indices: (K,) indices of the nodes in ``reference.points``.
            positions: (T, K, 3) node positions in the model frame (frame 0: the
                reference pose).
            rotations: (T, K, 3, 3) node rotations, relative to the reference pose.
            animation: The node sequence and the identity, in the frame of the input
                asset.

        Returns:
            ``animation`` with the animated asset (the representation's subclass).
        """
