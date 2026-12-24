from torch import nn

from spectramr.models.discriminators.patchgan_discriminator import PatchGANDiscriminator
from spectramr.models.layers.kan.kanu_net import KANU_Net
from spectramr.models.registry import register_model

# This file leverages the existing KANU_Net as the KAN GAN implementation.
# We just need to provide the standard getter functions.


def get_generator(
    in_channels: int = 1,
    out_channels: int = 1,
    bilinear: bool = False,
    norm_layer: type[nn.Module] = nn.InstanceNorm2d,
    opt: dict | None = None,
    **kwargs,
):
    """Gets the KAN-based U-Net (KANU_Net) generator."""
    return KANU_Net(
        in_channels=in_channels,
        out_channels=out_channels,
        bilinear=bilinear,
        norm_layer=norm_layer,
        opt=opt,
    )


def get_discriminator(in_channels=1, **kwargs):
    """Gets the PatchGAN discriminator.
    For a fair comparison, we can use the same discriminator across models.

    ``**kwargs`` reaches ``PatchGANDiscriminator``: ``ndf``, ``num_layers`` and
    ``use_spectral_norm`` are real knobs there, and dropping them made every one
    unreachable through this getter (non-negotiable 8). An unknown key now raises
    from the constructor rather than being discarded (non-negotiable 3).
    """
    return PatchGANDiscriminator(in_channels, **kwargs)


@register_model(name="kan_gan", training_mode="gan")
class KANGenerator(nn.Module):
    """KAN-based generator wrapper class."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        bilinear: bool = False,
        norm_layer: type[nn.Module] = nn.InstanceNorm2d,
        opt: dict | None = None,
        **kwargs,
    ):
        super().__init__()
        self.model = get_generator(
            in_channels=in_channels,
            out_channels=out_channels,
            bilinear=bilinear,
            norm_layer=norm_layer,
            opt=opt,
            **kwargs,
        )

    def forward(self, x):
        return self.model(x)


# ``input_domain`` is deliberately LEFT UNDECLARED (#1920): this is a thin wrapper whose
# input space is whatever ``get_discriminator()`` returns, which the wrapper does not
# constrain.
@register_model(role="discriminator", name="kan_discriminator", training_mode="gan")
class KANDiscriminator(nn.Module):
    """KAN-based discriminator wrapper class."""

    def __init__(self, in_channels=1, ndf=64, num_layers=3, use_spectral_norm=True):
        """
        Args:
            ndf (Any): PatchGAN base width.
            num_layers (Any): PatchGAN depth.
            use_spectral_norm (Any): PatchGAN spectral normalisation.
        """
        super().__init__()
        self.model = get_discriminator(
            in_channels, ndf=ndf, num_layers=num_layers, use_spectral_norm=use_spectral_norm
        )

    def forward(self, x):
        return self.model(x)
