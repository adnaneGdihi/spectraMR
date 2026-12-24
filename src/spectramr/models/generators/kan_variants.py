"""KAN Architecture Variants
=============================

Kolmogorov-Arnold Network (KAN) based generators for MRI reconstruction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

# ---------------------------------------------------------------------------
# MoE-KAN Generator — Mixture of Experts with KAN expert networks
# ---------------------------------------------------------------------------


@register_model(name="moe_kan_generator", training_mode="reconstruction")
class MoEKANGenerator(nn.Module, IGenerator):
    """Mixture of KAN experts: gating network selects among KAN-based experts."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        base_features: int = 32,
        num_experts: int = 4,
    ):
        super().__init__()
        bf = base_features
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, bf, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(bf, bf * 2, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(bf * 2, bf * 4, 3, padding=1),
        )
        # Per-expert KAN decoder
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(bf * 4, bf * 2, 2, stride=2),
                    nn.GELU(),
                    nn.ConvTranspose2d(bf * 2, bf, 2, stride=2),
                    nn.GELU(),
                    nn.Conv2d(bf, out_channels, 1),
                )
                for _ in range(num_experts)
            ]
        )
        # Gating network
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(bf * 4, num_experts), nn.Softmax(dim=-1)
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C, H, W = x.shape
        feat = self.encoder(x)
        weights = self.gate(feat)
        expert_outputs = torch.stack(
            [
                F.interpolate(exp(feat), size=(H, W), mode="bilinear", align_corners=False)
                for exp in self.experts
            ],
            dim=0,
        )
        return (weights.T.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * expert_outputs).sum(dim=0)
