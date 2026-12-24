"""Quantitative-map and unrolled-convex generator variants."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.blocks.conv_bn import ConvInstanceNormGELU
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

# ---------------------------------------------------------------------------
# 7. QMRI Network — quantitative MRI parameter mapping
# ---------------------------------------------------------------------------


@register_model(name="qmri_network", training_mode="reconstruction")
class QMRINetworkGenerator(nn.Module, IGenerator):
    """Multi-echo/multi-contrast input → quantitative maps (T1, T2, PD)."""

    def __init__(self, in_channels: int = 2, out_channels: int = 2, base_features: int = 32):
        super().__init__()
        bf = base_features
        self.encoder = nn.Sequential(
            ConvInstanceNormGELU(in_channels, bf),
            ConvInstanceNormGELU(bf, bf * 2),
            nn.MaxPool2d(2),
            ConvInstanceNormGELU(bf * 2, bf * 4),
        )
        self.param_decoder = nn.Sequential(
            nn.ConvTranspose2d(bf * 4, bf * 2, 2, stride=2),
            ConvInstanceNormGELU(bf * 2, bf),
            nn.Conv2d(bf, 3, 1),
        )
        self.synth_decoder = nn.Sequential(
            nn.Conv2d(3, bf, 3, padding=1), nn.GELU(), nn.Conv2d(bf, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        feat = self.encoder(x)
        params = self.param_decoder(feat)
        t1 = F.softplus(params[:, 0:1])
        t2 = F.softplus(params[:, 1:2])
        pd = torch.sigmoid(params[:, 2:3])
        qmaps = torch.cat([t1, t2, pd], dim=1)
        return self.synth_decoder(qmaps)


# ---------------------------------------------------------------------------
# 8. Differentiable Convex — convex optimization layer in the loop
# ---------------------------------------------------------------------------


@register_model(name="differentiable_convex", training_mode="reconstruction")
class DifferentiableConvexGenerator(nn.Module, IGenerator):
    """Unrolled proximal gradient with learned proximal operator."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        n_iters: int = 5,
        base_features: int = 32,
    ):
        super().__init__()
        self.n_iters = n_iters
        bf = base_features
        self.prox = nn.Sequential(
            ConvInstanceNormGELU(out_channels, bf),
            ConvInstanceNormGELU(bf, bf),
            nn.Conv2d(bf, out_channels, 1),
        )
        self.step_sizes = nn.Parameter(torch.ones(n_iters) * 0.1)
        self.init_pred = nn.Sequential(
            ConvInstanceNormGELU(in_channels, bf), nn.Conv2d(bf, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        pred = self.init_pred(x)
        for i in range(self.n_iters):
            grad = pred - x[:, : pred.shape[1]]
            pred = self.prox(pred - self.step_sizes[i] * grad)
        return pred
