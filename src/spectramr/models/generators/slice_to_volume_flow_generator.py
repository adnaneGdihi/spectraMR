"""Stage 2 of slice-to-volume generation: a rectified flow on the stage-1 latent grid.

The condition is what the scanner gave: a few slices of one volume, the mask that
says which, and the contrast. ``forward`` samples the whole volume.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.blocks.volume_nets import (
    VelocityUNet3d,
    encoder_trunk,
    pad_to_multiple,
    time_embedding,
)
from spectramr.models.generators.volume_latent_autoencoder import VolumeLatentAutoencoder
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model


def slice_mask(volume: Tensor, count: int, axis: int) -> Tensor:
    """1 on ``count`` evenly spaced slices of ``volume`` along ``axis``, endpoints included."""
    depth = volume.shape[axis]
    if not 1 <= count <= depth:
        raise ValueError(f"observed_slices={count} outside 1..{depth} on axis {axis}")
    index = torch.linspace(0, depth - 1, count, device=volume.device).round().long()
    keep = torch.zeros(depth, device=volume.device, dtype=volume.dtype)
    keep[index] = 1.0
    shape = [1] * volume.dim()
    shape[axis] = depth
    return keep.reshape(shape)


@register_model(
    name="slice_to_volume_flow",
    training_mode="generative",
    spatial_dims=(3,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    supports_contrast_conditioning=True,
)
class SliceToVolumeFlowGenerator(nn.Module, IGenerator):
    """Samples a volume from a few of its slices.

    Args:
        in_channels: Image channels.
        out_channels: Image channels of the volume.
        latent_channels, base_channels, levels, decoder_head, gaussians_per_cell:
            The stage-1 autoencoder's, which must match its checkpoint.
        width: Velocity-net width.
        observed_slices: Slices kept from the input, evenly spaced.
        slice_axis: Volume axis the slices are stacked on (2, 3 or 4).
        num_contrasts: Contrasts the model is conditioned on; above 1, ``contrast_idx`` is required.
        sample_steps: Euler steps of ``forward``.
        keep_observed: Write the observed slices back into the sample.
        vae_checkpoint_path, freeze_vae: ``model.warm_start``; the builder loads them.
    """

    #: Read by the audit's advertised-options check.
    OPTION_SCHEMA: ClassVar[dict[str, list[Any]]] = {"freeze_vae": [True]}

    takes_volumes = True
    #: Latent of the last sample, for :meth:`primitives`.
    last_latent: Tensor | None = None

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        latent_channels: int = 8,
        base_channels: int = 32,
        levels: int = 2,
        decoder_head: str = "conv",
        gaussians_per_cell: int = 8,
        width: int = 64,
        observed_slices: int = 4,
        slice_axis: int = 4,
        num_contrasts: int = 1,
        sample_steps: int = 25,
        keep_observed: bool = True,
        vae_checkpoint_path: str | None = None,
        freeze_vae: bool = True,
    ) -> None:
        super().__init__()
        if slice_axis not in (2, 3, 4):
            raise ConfigurationError(f"slice_axis={slice_axis} must be 2, 3 or 4.")
        if freeze_vae is not True:
            raise ConfigurationError(
                "slice_to_volume_flow trains no autoencoder: the flow loss encodes without "
                "gradient and never decodes. Set model.warm_start.freeze_vae: true."
            )
        self.observed_slices = observed_slices
        self.num_contrasts = num_contrasts
        self.slice_axis = slice_axis
        self.sample_steps = sample_steps
        self.keep_observed = keep_observed
        self.levels = levels
        self.autoencoder = VolumeLatentAutoencoder(
            in_channels=out_channels,
            out_channels=out_channels,
            latent_channels=latent_channels,
            base_channels=base_channels,
            levels=levels,
            decoder_head=decoder_head,
            gaussians_per_cell=gaussians_per_cell,
        )
        self.condition = encoder_trunk(in_channels + 1, base_channels, width, levels)
        self.contrast = nn.Embedding(num_contrasts, width)
        self.velocity = VelocityUNet3d(latent_channels, width, width, width)
        self.width = width
        self.register_buffer("autoencoder_loaded", torch.zeros((), dtype=torch.bool))

    def load_autoencoder_state(
        self, state: Mapping[str, Tensor], *, freeze: bool, source: str
    ) -> None:
        """Restore the stage-1 ``encoder.*`` / ``head.*`` weights, all of them or raise."""
        del freeze  # ``freeze_vae: false`` is refused at construction
        wanted = self.autoencoder.state_dict()
        for prefix in ("", "module.", "autoencoder."):
            found = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            if wanted.keys() <= found.keys():
                self.autoencoder.load_state_dict({k: found[k] for k in wanted})
                self.autoencoder.requires_grad_(False)
                self.autoencoder_loaded.fill_(True)
                return
        raise RuntimeError(
            f"vae_checkpoint_path={source} does not hold a volume_latent_autoencoder with this "
            "arm's latent_channels, base_channels, levels and decoder_head."
        )

    def train(self, mode: bool = True) -> SliceToVolumeFlowGenerator:
        super().train(mode)
        self.autoencoder.eval()
        return self

    def primitives(self, shape: tuple[int, ...]) -> dict[str, Tensor]:
        """The representation behind the last sample; see the autoencoder's method."""
        if self.last_latent is None:
            raise RuntimeError("primitives() needs a sample: call the model first.")
        return self.autoencoder.primitives(self.last_latent, shape)

    def observe(self, volume: Tensor) -> Tensor:
        """``volume`` with every unobserved slice zeroed: what the model is given."""
        return volume * slice_mask(volume, self.observed_slices, self.slice_axis)

    def _context(
        self, volume: Tensor, contrast_idx: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        mask = slice_mask(volume, self.observed_slices, self.slice_axis)
        mask_channel = mask.expand(volume.shape[0], 1, *volume.shape[2:])
        observed = torch.cat([volume * mask, mask_channel], dim=1)
        cond = self.condition(pad_to_multiple(observed, 2**self.levels))
        if contrast_idx is None:
            if self.num_contrasts > 1:
                raise ValueError(
                    f"num_contrasts={self.num_contrasts} needs contrast_idx in the batch."
                )
            contrast_idx = torch.zeros(volume.shape[0], dtype=torch.long, device=volume.device)
        return mask, cond, self.contrast(contrast_idx.view(-1))

    def flow_loss(
        self, observed: Tensor, target: Tensor, contrast_idx: Tensor | None = None
    ) -> Tensor:
        """Rectified-flow matching on the target's latent: ``|v(z_t, t) - (z_1 - z_0)|^2``."""
        _, cond, contrast = self._context(observed, contrast_idx)
        with torch.no_grad():
            z1, _ = self.autoencoder.encode(pad_to_multiple(target, 2**self.levels))
        z0 = torch.randn_like(z1)
        t = torch.rand(z1.shape[0], device=z1.device)
        zt = torch.lerp(z0, z1, t[:, None, None, None, None])
        embedding = time_embedding(t, self.width) + contrast
        return nn.functional.mse_loss(self.velocity(zt, cond, embedding), z1 - z0)

    def forward(self, x: Tensor, contrast_idx: Tensor | None = None, **_: Any) -> Tensor:
        """A volume whose evenly spaced ``observed_slices`` are those of ``x``."""
        mask, cond, contrast = self._context(x, contrast_idx)
        z = torch.randn(
            x.shape[0], self.autoencoder.latent_channels, *cond.shape[2:], device=x.device
        )
        for step in range(self.sample_steps):
            t = x.new_full((x.shape[0],), step / self.sample_steps)
            embedding = time_embedding(t, self.width) + contrast
            z = z + self.velocity(z, cond, embedding) / self.sample_steps
        self.last_latent = z
        volume = self.autoencoder.decode(z)[..., : x.shape[2], : x.shape[3], : x.shape[4]]
        return torch.lerp(volume, x, mask) if self.keep_observed else volume

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape
