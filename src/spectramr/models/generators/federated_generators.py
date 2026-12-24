"""Federated-learning generators (split-compatible and adapter variants)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.blocks.conv_bn import ConvInstanceNormGELU
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

# ---------------------------------------------------------------------------
# 5. Federated Learning Generator — split-compatible architecture
# ---------------------------------------------------------------------------


@register_model(name="federated_learning", training_mode="reconstruction")
class FederatedLearningGenerator(nn.Module, IGenerator):
    """Generator with separable local/global parameters for federated aggregation."""

    def __init__(self, in_channels: int = 2, out_channels: int = 2, base_features: int = 32):
        super().__init__()
        bf = base_features
        # Global (shared) parameters
        self.global_enc = nn.Sequential(
            ConvInstanceNormGELU(in_channels, bf), nn.MaxPool2d(2), ConvInstanceNormGELU(bf, bf * 2)
        )
        self.global_dec = nn.Sequential(
            nn.ConvTranspose2d(bf * 2, bf, 2, stride=2), nn.Conv2d(bf, out_channels, 1)
        )
        # Local (site-specific) adapter
        self.local_adapter = nn.Sequential(
            nn.Conv2d(bf * 2, bf * 2, 1), nn.GELU(), nn.Conv2d(bf * 2, bf * 2, 1)
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        feat = self.global_enc(x)
        feat = feat + self.local_adapter(feat)
        return self.global_dec(feat)


# ---------------------------------------------------------------------------
# 6. Federated Adapter — adapter modules for pre-trained federated model
# ---------------------------------------------------------------------------


@register_model(name="federated_adapter", training_mode="reconstruction")
class FederatedAdapter(nn.Module, IGenerator):
    """Lightweight adapter layers injected into a frozen federated backbone."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        base_features: int = 32,
        bottleneck: int = 8,
    ):
        super().__init__()
        bf = base_features
        self.backbone = nn.Sequential(
            ConvInstanceNormGELU(in_channels, bf),
            nn.MaxPool2d(2),
            ConvInstanceNormGELU(bf, bf * 2),
            nn.MaxPool2d(2),
            ConvInstanceNormGELU(bf * 2, bf * 4),
        )
        # Adapter: down-project → nonlinearity → up-project
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(bf * (2**i), bottleneck, 1),
                    nn.GELU(),
                    nn.Conv2d(bottleneck, bf * (2**i), 1),
                )
                for i in range(3)
            ]
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(bf * 4, bf * 2, 2, stride=2),
            ConvInstanceNormGELU(bf * 2, bf),
            nn.ConvTranspose2d(bf, bf, 2, stride=2),
            nn.Conv2d(bf, out_channels, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        h = x
        stage = 0
        for layer in self.backbone:
            h = layer(h)
            # One adapter per conv stage; indexing by layer position also hit the pools.
            if isinstance(layer, ConvInstanceNormGELU):
                h = h + self.adapters[stage](h)
                stage += 1
        out = self.decoder(h)
        return F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
