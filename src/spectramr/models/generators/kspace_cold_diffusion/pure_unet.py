"""The pure k-space U-Net backbone (``unet`` with ``force_pure_kspace``)."""

import torch
import torch.nn.functional as F
from torch import nn

from spectramr.models.blocks.activation import ComplexActivation
from spectramr.models.blocks.complex_channel_gain import ComplexChannelGain
from spectramr.models.blocks.contrast_conditioning import (
    fuse_contrast_embedding,
)
from spectramr.models.blocks.timestep_embedding import private_sinusoid_frequencies
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.crop_pad import (
    KSpaceCrop,
    KSpacePad,
)


class PureKSpaceUNet(nn.Module):
    """Pure K-Space Complex U-Net backbone with time conditioning.

    Now supports time embedding for diffusion models.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        features: tuple[int, ...] = (64, 128, 256, 512),
        time_embedding_dim: int = 256,
        num_bottleneck_reflect_pad_layers: int = 2,
    ):
        super().__init__()
        from spectramr.models.layers.complex_conv import ComplexConv2d

        self.encoder = nn.ModuleList()
        self.pooling = KSpaceCrop(scale_factor=2)
        self.time_embedding_dim = time_embedding_dim

        if in_channels % 2 != 0:
            raise ValueError(
                f"PureKSpaceUNet expects even input channels (Real+Imag), got {in_channels}"
            )

        # Time embedding MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_dim, time_embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embedding_dim * 4, time_embedding_dim),
        )

        # Time projection for each encoder level
        self.time_projs = nn.ModuleList()

        cin = in_channels // 2

        # Determine bottleneck threshold (Phase 5: config-driven)
        # Use num_bottleneck_reflect_pad_layers to determine which layers get reflect padding
        # e.g., if num_bottleneck_reflect_pad_layers=2 and features has 4 items,
        # apply reflect padding to indices 2 and 3 (the last 2 layers)
        bottleneck_start_idx = max(0, len(features) - num_bottleneck_reflect_pad_layers)  # noqa: F841

        for idx, f in enumerate(features):  # noqa: B007
            # Use ComplexConv2d with circular padding to prevent boundary ringing in k-space
            conv_class = ComplexConv2d

            self.encoder.append(
                nn.Sequential(
                    conv_class(cin, f, 3, padding=1, padding_mode="circular", bias=False),
                    nn.Identity(),  # NO normalization in k-space: frequency bins are orthogonal, not spatial features
                    ComplexActivation(
                        f
                    ),  # Phase-safe activation instead of nn.SiLU (Trabelsi et al. 2018)
                    conv_class(f, f, 3, padding=1, padding_mode="circular", bias=False),
                    nn.Identity(),  # NO normalization in k-space
                    ComplexActivation(
                        f
                    ),  # Phase-safe activation instead of nn.SiLU (Trabelsi et al. 2018)
                )
            )
            self.time_projs.append(ComplexChannelGain(time_embedding_dim, f * 2))
            cin = f

        self.decoder = nn.ModuleList()
        self.decoder_time_projs = nn.ModuleList()
        self.upsample = KSpacePad(scale_factor=2)

        features_rev = features[::-1]
        for i, f in enumerate(features_rev[:-1]):
            target_f = features_rev[i + 1]
            self.decoder_time_projs.append(ComplexChannelGain(time_embedding_dim, target_f * 2))
            self.decoder.append(
                nn.Sequential(
                    ComplexConv2d(f, target_f, 3, padding=1, padding_mode="circular", bias=False),
                    nn.Identity(),  # NO normalization in k-space
                    ComplexActivation(
                        target_f
                    ),  # Phase-safe activation instead of nn.SiLU (Trabelsi et al. 2018)
                )
            )

        if out_channels % 2 != 0:
            raise ValueError(f"PureKSpaceUNet expects even output channels, got {out_channels}")
        # bias=False: k-space constant term creates spatial Dirac delta singularity (Hammernik et al. 2018)
        self.final = ComplexConv2d(
            features[0],
            out_channels // 2,
            3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )

    def _get_sinusoidal_embedding(self, timesteps: torch.Tensor, dim: int) -> torch.Tensor:
        """Generate sinusoidal timestep embeddings."""
        half_dim = dim // 2
        freqs = private_sinusoid_frequencies(half_dim, timesteps.device)
        emb = timesteps[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

    def forward(
        self, x: torch.Tensor, timesteps: torch.Tensor | None = None, **kwargs
    ) -> torch.Tensor:
        """Forward pass with optional time conditioning.

        Args:
            x: K-space input (B, C, H, W) with C=2 (real/imag)
            timesteps: Timestep indices (B,) for diffusion conditioning
        """
        # Generate time embedding
        if timesteps is not None:
            t_emb = self._get_sinusoidal_embedding(timesteps, self.time_embedding_dim)
            t_emb = self.time_mlp(t_emb)
        else:
            t_emb = None

        # The contrast conditions the encoder as well as the decoder: a decoder-only
        # contrast leaves every skip feature contrast-blind.
        combined_emb = fuse_contrast_embedding(
            t_emb, kwargs.get("contrast_emb"), owner="PureKSpaceUNet"
        )

        skips = []
        for i, block in enumerate(self.encoder):
            x = block(x)
            x = self.time_projs[i](x, combined_emb)

            skips.append(x)
            x = self.pooling(x)

        # Decode
        for i, block in enumerate(self.decoder):
            skip = skips[-(i + 1)]
            x = self.upsample(x, target_shape=skip.shape[-2:])
            x = x + skip
            x = block(x)
            x = self.decoder_time_projs[i](x, combined_emb)

        x = self.upsample(x)
        x = x + skips[0]
        x = self.final(x)
        return x
