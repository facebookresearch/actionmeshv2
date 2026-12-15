# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""3D Gaussians: the container of the Gaussian representation, its PLY files and its
renders (gsplat).

Values are activated, as a renderer uses them: unit quaternions (w first), scales
(standard deviations) along each Gaussian's axes, opacities in [0, 1], and colors as
spherical-harmonic (SH) coefficients. PLY files hold them as 3D Gaussian splatting
tools do: log scales, opacity logits, SH coefficients ``f_dc_*`` and ``f_rest_*``.
"""

from dataclasses import dataclass, fields

import numpy as np
import torch
from actionmeshv2.nodes import transform_points

_PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}


@dataclass
class Gaussians:
    """N 3D Gaussians, on one device.

    Attributes:
        positions: (N, 3) centers.
        rotations: (N, 4) unit quaternions (w, x, y, z).
        scales: (N, 3) scales along each Gaussian's axes.
        opacities: (N,) opacities in [0, 1].
        colors: (N, S, 3) SH coefficients of the colors, S = (degree + 1)^2 (S = 1:
            no view dependence).
    """

    positions: torch.Tensor
    rotations: torch.Tensor
    scales: torch.Tensor
    opacities: torch.Tensor
    colors: torch.Tensor

    def __len__(self) -> int:
        return self.positions.shape[0]

    def subset(self, keep: torch.Tensor) -> "Gaussians":
        """The Gaussians selected by a (N,) mask or index tensor."""
        return Gaussians(*(getattr(self, f.name)[keep] for f in fields(self)))

    def to(self, device: torch.device | str) -> "Gaussians":
        """The Gaussians on ``device``."""
        return Gaussians(*(getattr(self, f.name).to(device) for f in fields(self)))

    def transformed(self, matrix: torch.Tensor) -> "Gaussians":
        """The Gaussians under a (4, 4) similarity: rotation, uniform scale, translation
        (rotating colors of SH degree above 0 is not supported)."""
        matrix = matrix.to(self.positions.device, torch.float64)
        scale = matrix[:3, 0].norm()
        rotation = matrix[:3, :3] / scale
        rotations = self.rotations
        eye = torch.eye(3, dtype=rotation.dtype, device=rotation.device)
        if not torch.equal(rotation, eye):
            if self.colors.shape[1] > 1:
                raise NotImplementedError("rotating SH colors of degree above 0")
            quaternion = _matrix_to_quaternion(rotation).to(rotations.dtype)
            rotations = _quaternion_multiply(quaternion, rotations)
        return Gaussians(
            transform_points(self.positions.double(), matrix).to(self.positions.dtype),
            rotations,
            self.scales * scale.to(self.scales.dtype),
            self.opacities,
            self.colors,
        )


def rasterize(
    gaussians: Gaussians,
    viewmats: torch.Tensor,
    intrinsics: torch.Tensor,
    size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(V, size, size, 3) colors and (V, size, size, 1) alphas of square views of the
    Gaussians (gsplat), from (V, 4, 4) OpenCV world-to-camera matrices and (V, 3, 3)
    pixel intrinsics; the colors are premultiplied by the alphas (black background)."""
    # 3D Gaussians only (installed apart).
    from gsplat import rasterization

    colors, alphas, _ = rasterization(
        means=gaussians.positions.float(),
        quats=gaussians.rotations.float(),
        scales=gaussians.scales.float(),
        opacities=gaussians.opacities.float(),
        colors=gaussians.colors.float(),
        viewmats=viewmats,
        Ks=intrinsics,
        width=size,
        height=size,
        sh_degree=int(gaussians.colors.shape[1] ** 0.5) - 1,
        near_plane=0.001,
    )
    return colors, alphas


# ----------------------------------------------------------------------
# PLY files
# ----------------------------------------------------------------------


def save_ply(gaussians: Gaussians, path: str) -> None:
    """Write the Gaussians to a binary PLY file, as 3D Gaussian splatting tools read
    it."""
    g = gaussians.to("cpu")
    num_rest = 3 * (g.colors.shape[1] - 1)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += [f"f_rest_{i}" for i in range(num_rest)]
    names += ["opacity", "scale_0", "scale_1", "scale_2"]
    names += ["rot_0", "rot_1", "rot_2", "rot_3"]
    opacities = g.opacities.double().clamp(1e-7, 1 - 1e-7)
    values = torch.cat(
        [
            g.positions,
            torch.zeros_like(g.positions),
            g.colors[:, 0],
            # f_rest_*: every coefficient of red, then green, then blue.
            g.colors[:, 1:].transpose(1, 2).reshape(len(g), num_rest),
            (opacities.log() - (-opacities).log1p()).float()[:, None],
            g.scales.log(),
            torch.nn.functional.normalize(g.rotations, dim=-1),
        ],
        dim=1,
    )
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(g)}",
        *(f"property float {name}" for name in names),
        "end_header",
    ]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(values.numpy().astype("<f4").tobytes())


def load_ply(path: str) -> Gaussians:
    """Read the Gaussians of a binary PLY file of 3D Gaussian splatting."""
    with open(path, "rb") as f:
        lines = []
        while not lines or lines[-1] != "end_header":
            lines.append(f.readline().decode("ascii").strip())
        data = f.read()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"{path}: only binary little-endian PLY files are read")
    count = next(
        int(line.split()[2]) for line in lines if line.startswith("element vertex")
    )
    properties = [line.split()[1:] for line in lines if line.startswith("property")]
    if any(kind not in _PLY_TYPES for kind, _ in properties):
        raise ValueError(f"{path}: only float properties are read")
    dtype = np.dtype([(name, _PLY_TYPES[kind]) for kind, name in properties])
    vertices = np.frombuffer(data, dtype=dtype, count=count)

    def columns(*names: str) -> torch.Tensor:
        """(count, len(names)) float32 values of the properties ``names``."""
        return torch.from_numpy(
            np.stack([vertices[name].astype(np.float32) for name in names], axis=1)
        )

    num_rest = sum(name.startswith("f_rest_") for _, name in properties)
    rest = columns(*(f"f_rest_{i}" for i in range(num_rest))) if num_rest else None
    colors = columns("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
    if rest is not None:
        colors = torch.cat([colors, rest.reshape(count, 3, -1).transpose(1, 2)], dim=1)
    return Gaussians(
        positions=columns("x", "y", "z"),
        rotations=torch.nn.functional.normalize(
            columns(*(f"rot_{i}" for i in range(4))), dim=-1
        ),
        scales=columns("scale_0", "scale_1", "scale_2").exp(),
        opacities=torch.sigmoid(columns("opacity")[:, 0]),
        colors=colors,
    )


# ----------------------------------------------------------------------
# Rotations
# ----------------------------------------------------------------------


def _matrix_to_quaternion(m: torch.Tensor) -> torch.Tensor:
    """(4,) unit quaternion (w, x, y, z) of a (3, 3) rotation, from its largest
    component, the most accurate (Shepperd's method)."""
    # Row i is 4 q_i (w, x, y, z): q up to its scale, which normalization removes.
    rows = torch.stack(
        [
            torch.stack(
                [
                    1 + m[0, 0] + m[1, 1] + m[2, 2],
                    m[2, 1] - m[1, 2],
                    m[0, 2] - m[2, 0],
                    m[1, 0] - m[0, 1],
                ]
            ),
            torch.stack(
                [
                    m[2, 1] - m[1, 2],
                    1 + m[0, 0] - m[1, 1] - m[2, 2],
                    m[0, 1] + m[1, 0],
                    m[0, 2] + m[2, 0],
                ]
            ),
            torch.stack(
                [
                    m[0, 2] - m[2, 0],
                    m[0, 1] + m[1, 0],
                    1 - m[0, 0] + m[1, 1] - m[2, 2],
                    m[1, 2] + m[2, 1],
                ]
            ),
            torch.stack(
                [
                    m[1, 0] - m[0, 1],
                    m[0, 2] + m[2, 0],
                    m[1, 2] + m[2, 1],
                    1 - m[0, 0] - m[1, 1] + m[2, 2],
                ]
            ),
        ]
    )
    row = rows[rows.diagonal().argmax()]
    return row / row.norm()


def _quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton products a b of (..., 4) quaternions (w, x, y, z): b, then a."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )
