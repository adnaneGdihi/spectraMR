"""Stage 1 of slice-to-volume generation: a 3-D KL autoencoder with a selectable decoder head."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.blocks.volume_nets import encoder_trunk, pad_to_multiple
from spectramr.models.blocks.volume_render_heads import DECODER_HEADS
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model


@register_model(
    name="volume_latent_autoencoder",
    training_mode="vae",
    spatial_dims=(3,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    requires_paired_data=False,
)
class VolumeLatentAutoencoder(nn.Module, IGenerator):
    """Encodes a volume to a dense latent grid and decodes it through one head.

    Args:
        in_channels: Image channels.
        out_channels: Reconstruction channels.
        latent_channels: Channels of the latent grid.
        base_channels: Width of the first encoder level.
        levels: Downsamplings; each axis of the volume must divide by ``2**levels``.
        decoder_head: ``conv``, ``radiance_field``, ``gaussian`` or ``mesh``.
        gaussians_per_cell: Gaussians per latent voxel (``gaussian`` head only).
    """

    takes_volumes = True

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        latent_channels: int = 8,
        base_channels: int = 32,
        levels: int = 2,
        decoder_head: str = "conv",
        gaussians_per_cell: int = 8,
    ) -> None:
        super().__init__()
        if decoder_head not in DECODER_HEADS:
            raise ConfigurationError(
                f"decoder_head={decoder_head!r} is not one of {sorted(DECODER_HEADS)}."
            )
        self.latent_channels = latent_channels
        self.levels = levels
        self.decoder_head = decoder_head
        self.encoder = encoder_trunk(in_channels, base_channels, 2 * latent_channels, levels)
        self.head = DECODER_HEADS[decoder_head](
            latent=latent_channels,
            base=base_channels,
            out_channels=out_channels,
            levels=levels,
            **({"gaussians": gaussians_per_cell} if decoder_head == "gaussian" else {}),
        )

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """``(mu, logvar)`` of a ``[B, C, D1, D2, D3]`` volume."""
        step = 2**self.levels
        if x.dim() != 5 or any(n % step for n in x.shape[2:]):
            raise ValueError(
                f"expected [B, C, *volume] with axes divisible by {step}, got {tuple(x.shape)}"
            )
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        return mu, logvar.clamp(-30.0, 20.0)

    def decode(self, z: Tensor) -> Tensor:
        return self.head(z)

    @torch.no_grad()
    def primitives(self, z: Tensor, shape: tuple[int, ...]) -> dict[str, Tensor]:
        """What ``z`` decodes through besides voxels, for the first item of the batch.

        ``gaussians`` ``[N, 7]`` (centre, sigma, amplitude of channel 0, in voxels)
        or ``occupancy`` cropped to ``shape``; empty for the other heads.
        """
        if self.decoder_head == "mesh":
            occupancy = self.head.occupancy_and_intensity(z[:1])[0]
            return {"occupancy": occupancy[0, 0, : shape[0], : shape[1], : shape[2]]}
        if self.decoder_head != "gaussian":
            return {}
        centre, sigma, amplitude = self.head.primitives(z[:1])
        scale = 2**self.levels
        cells = torch.meshgrid(
            *[torch.arange(n, device=z.device) for n in z.shape[2:]], indexing="ij"
        )
        centre = (torch.stack(cells)[None, None] + centre) * scale - 0.5
        table = torch.cat([centre, sigma * scale, amplitude[:, :, :1] / self.head.gaussians], dim=2)
        return {"gaussians": table[0].permute(0, 2, 3, 4, 1).reshape(-1, 7)}

    def forward(self, x: Tensor, **_: Any) -> dict[str, Tensor]:
        """The dict the VAE strategy reads: reconstruction, ``mu``, ``logvar``."""
        mu, logvar = self.encode(pad_to_multiple(x, 2**self.levels))
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        reconstruction = self.decode(z)[..., : x.shape[2], : x.shape[3], : x.shape[4]]
        return {"reconstruction": reconstruction, "mu": mu, "logvar": logvar, "z": z}

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape
