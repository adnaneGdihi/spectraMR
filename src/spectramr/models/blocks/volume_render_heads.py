"""Decoder heads that turn a latent grid into an intensity volume.

The three representations of TRELLIS, restated for MRI, where a voxel is tissue
intensity rather than an opaque surface seen by a camera: a radiance field is a
coordinate MLP without view dependence or ray compositing, Gaussians are summed
(not alpha-blended), and the mesh head learns an occupancy gate whose 0.5 level
set is the exported surface.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from spectramr.models.blocks.volume_nets import decoder_trunk


def voxel_coordinates(shape: tuple[int, int, int], device: torch.device) -> Tensor:
    """Voxel centres in ``[-1, 1]``, ``[D, H, W, 3]`` in ``grid_sample``'s ``(x, y, z)`` order."""
    axes = [(torch.arange(n, device=device) + 0.5) / n * 2.0 - 1.0 for n in shape]
    z, y, x = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([x, y, z], dim=-1)


class ConvHead(nn.Module):
    """Plain transposed path: the latent grid is upsampled to voxels."""

    def __init__(self, latent: int, base: int, out_channels: int, levels: int, **_: int) -> None:
        super().__init__()
        self.net = decoder_trunk(latent, base, out_channels, levels)

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


class RadianceFieldHead(nn.Module):
    """Intensity as an MLP of (latent feature at the point, point), for any output grid."""

    def __init__(self, latent: int, base: int, out_channels: int, levels: int, **_: int) -> None:
        super().__init__()
        self.upscale = 2**levels
        self.mlp = nn.Sequential(
            nn.Linear(latent + 3, base * 4),
            nn.SiLU(),
            nn.Linear(base * 4, base * 4),
            nn.SiLU(),
            nn.Linear(base * 4, out_channels),
        )

    def forward(self, z: Tensor, shape: tuple[int, int, int] | None = None) -> Tensor:
        shape = shape or tuple(n * self.upscale for n in z.shape[2:])
        grid = voxel_coordinates(shape, z.device).to(z.dtype)
        grid = grid[None].expand(z.shape[0], -1, -1, -1, -1)
        features = nn.functional.grid_sample(
            z, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        points = torch.cat([features.permute(0, 2, 3, 4, 1), grid], dim=-1)
        return self.mlp(points).permute(0, 4, 1, 2, 3)


class GaussianHead(nn.Module):
    """``gaussians`` axis-aligned Gaussians per latent voxel, summed onto the voxel grid.

    Each latent voxel owns the ``s^3`` output voxels below it (``s = 2**levels``);
    a Gaussian is evaluated on that block and its neighbours (``3s`` wide), so the
    cost is linear in the output volume.
    """

    def __init__(
        self, latent: int, base: int, out_channels: int, levels: int, gaussians: int = 8
    ) -> None:
        super().__init__()
        self.scale = 2**levels
        self.gaussians = gaussians
        self.out_channels = out_channels
        # per Gaussian: centre (3), log sigma (3), amplitude (out_channels)
        self.parameters_net = nn.Sequential(
            nn.Conv3d(latent, base * 4, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(base * 4, gaussians * (6 + out_channels), 1),
        )

    def primitives(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``(centre, sigma, amplitude)`` as ``[B, K, 3|3|C, d, h, w]``, in latent-cell units."""
        raw = self.parameters_net(z)
        raw = raw.reshape(z.shape[0], self.gaussians, -1, *z.shape[2:])
        centre = raw[:, :, :3].tanh() + 0.5  # may move into a neighbouring cell
        sigma = 0.05 + nn.functional.softplus(raw[:, :, 3:6] - 1.0).clamp(max=1.0)
        return centre, sigma, raw[:, :, 6:]

    def forward(self, z: Tensor) -> Tensor:
        centre, sigma, amplitude = self.primitives(z)
        s = self.scale
        batch, k = z.shape[:2][0], self.gaussians
        cells = z.shape[2:]
        offsets = (torch.arange(3 * s, device=z.device, dtype=z.dtype) + 0.5) / s - 1.0
        weights = []
        for axis in range(3):
            delta = offsets[None, None, :, None, None, None] - centre[:, :, axis : axis + 1]
            weights.append(torch.exp(-0.5 * (delta / sigma[:, :, axis : axis + 1]) ** 2))
        # separable product, then summed over the K Gaussians of each cell
        blocks = torch.einsum(
            "bkcdhw,bkidhw,bkjdhw,bkldhw->bcdhwijl", amplitude, weights[0], weights[1], weights[2]
        )
        blocks = blocks.permute(0, 1, 5, 6, 7, 2, 3, 4).reshape(
            batch * self.out_channels, (3 * s) ** 3, -1
        )
        size = tuple(n * s for n in cells)
        out = _fold3d(blocks, size, kernel=3 * s, stride=s, padding=s)
        return out.reshape(batch, self.out_channels, *size) / k


def _fold3d(
    blocks: Tensor, size: tuple[int, ...], kernel: int, stride: int, padding: int
) -> Tensor:
    """Sum overlapping cubic blocks ``[N, kernel^3, cells]`` into ``[N, *size]``."""
    n = blocks.shape[0]
    cells = tuple(s // stride for s in size)
    grids = [
        (torch.arange(c, device=blocks.device) * stride - padding)[:, None]
        + torch.arange(kernel, device=blocks.device)
        for c in cells
    ]
    padded = tuple(s + 2 * padding for s in size)
    z = grids[0] + padding
    y = grids[1] + padding
    x = grids[2] + padding
    index = (
        z.T[:, None, None, :, None, None] * padded[1] * padded[2]
        + y.T[None, :, None, None, :, None] * padded[2]
        + x.T[None, None, :, None, None, :]
    )
    out = blocks.new_zeros(n, padded[0] * padded[1] * padded[2])
    out.index_add_(1, index.reshape(-1), blocks.reshape(n, -1))
    out = out.reshape(n, *padded)
    return out[:, padding:-padding, padding:-padding, padding:-padding]


class MeshHead(nn.Module):
    """Intensity over background, blended by a learned occupancy whose 0.5 level set is the surface.

    A closed gate gives :attr:`background`, the air of a volume scaled to ``[-1, 1]``.
    """

    background = -1.0

    def __init__(self, latent: int, base: int, out_channels: int, levels: int, **_: int) -> None:
        super().__init__()
        self.net = decoder_trunk(latent, base, out_channels + 1, levels)

    def occupancy_and_intensity(self, z: Tensor) -> tuple[Tensor, Tensor]:
        raw = self.net(z)
        return raw[:, :1].sigmoid(), raw[:, 1:]

    def forward(self, z: Tensor) -> Tensor:
        occupancy, intensity = self.occupancy_and_intensity(z)
        return occupancy * intensity + (1 - occupancy) * self.background


#: ``model.model_kwargs.decoder_head`` values.
DECODER_HEADS: dict[str, type[nn.Module]] = {
    "conv": ConvHead,
    "radiance_field": RadianceFieldHead,
    "gaussian": GaussianHead,
    "mesh": MeshHead,
}
