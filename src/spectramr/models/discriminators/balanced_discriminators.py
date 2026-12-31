"""The Real-ESRGAN critic with a scalar score per sample."""


import torch
import torch.nn.functional as F
from torch import nn

# Imported hard. Under `except ImportError: IDiscriminator = nn.Module` the class
# below silently changed base depending on whether a first-party import resolved --
# present meant "not an nn.Module", absent meant "is one" -- so the same source
# defined two different types and nothing reported which one you got (NN3, NN18).
from spectramr.models.interfaces import IDiscriminator
from spectramr.models.registry import register_model

# Import PatchGAN as backbone
try:
    from .patchgan_discriminator import PatchGANDiscriminator
except ImportError:
    PatchGANDiscriminator = None


# Real-ESRGAN's UNetDiscriminatorSN backbone -- a natural-image super-resolution critic
# operating on real-valued magnitude images. No internal transform.
@register_model(
    role="discriminator", name="realesrgan_discriminator", training_mode="gan", input_domain="image"
)
class RealESRGANDiscriminator(IDiscriminator, nn.Module):
    """Thin wrapper around Real-ESRGAN's UNetDiscriminatorSN to adapt output
    to a scalar per-sample score compatible with existing training code.

    - Uses spectral normalization inside the backbone.
    - Global average pooling over spatial dims.
    - Applies sigmoid for BCE compatibility (can be toggled off if needed).
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_feat: int = 64,
        skip_connection: bool = True,
        use_sigmoid: bool = True,
        use_spectral_norm: bool = False,
    ):
        super().__init__()
        if PatchGANDiscriminator is None:
            raise ImportError("PatchGANDiscriminator not available in this environment")
        # Use PatchGANDiscriminator as backbone with new parameters
        self.backbone = PatchGANDiscriminator(
            in_channels=in_channels,
            ndf=num_feat,
            num_layers=3,
            use_spectral_norm=use_spectral_norm,
        )
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        if return_features:
            y, features = self.backbone(x, return_features=True)
        else:
            y = self.backbone(x)
            features = None

        # y is [B,1,H,W]; pool to [B,1]
        if y.dim() == 4:
            y = F.adaptive_avg_pool2d(y, 1)
            y = y.view(y.size(0), -1)
        if self.use_sigmoid:
            y = torch.sigmoid(y)
        # Return shape [B] to match previous discriminators
        output = y.view(-1, 1).squeeze(1)

        if return_features:
            return output, features
        return output

    def discriminate(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Discriminate real vs fake samples."""
        return self.forward(x)

    def get_feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract feature maps for feature matching."""
        features = {}
        if hasattr(self.backbone, "get_feature_maps"):
            # If backbone supports feature extraction
            features = self.backbone.get_feature_maps(x)
        else:
            # Fallback: extract from forward pass with features
            _, features = self.forward(x, return_features=True)
        return features

    @property
    def name(self) -> str:
        """Returns the model name."""
        return "RealESRGANDiscriminator"

    def get_parameter_count(self) -> int:
        """Returns the total number of parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
