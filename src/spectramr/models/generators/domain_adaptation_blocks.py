"""Normalisation blocks of the domain-adaptation generators."""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Batch Harmonization — adaptive normalization for multi-site data
# ---------------------------------------------------------------------------


class _AdaptiveInstanceNorm2d(nn.Module):
    """Instance norm with learnable per-site affine parameters."""

    def __init__(self, ch: int, n_sites: int = 8):
        super().__init__()
        self.norm = nn.InstanceNorm2d(ch, affine=False)
        self.gamma = nn.Embedding(n_sites, ch)
        self.beta = nn.Embedding(n_sites, ch)
        nn.init.ones_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)

    def forward(self, x: torch.Tensor, site_id: int = 0) -> torch.Tensor:
        out = self.norm(x)
        g = self.gamma(torch.tensor(site_id, device=x.device)).unsqueeze(-1).unsqueeze(-1)
        b = self.beta(torch.tensor(site_id, device=x.device)).unsqueeze(-1).unsqueeze(-1)
        return out * g + b


class _SPADE(nn.Module):
    """Spatially Adaptive Denormalization."""

    def __init__(self, norm_ch: int, cond_ch: int):
        super().__init__()
        self.norm = nn.InstanceNorm2d(norm_ch, affine=False)
        self.mlp = nn.Sequential(nn.Conv2d(cond_ch, 64, 3, padding=1), nn.ReLU())
        self.gamma = nn.Conv2d(64, norm_ch, 3, padding=1)
        self.beta = nn.Conv2d(64, norm_ch, 3, padding=1)

    def forward(self, x: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        seg = F.interpolate(seg, size=x.shape[2:], mode="nearest")
        actv = self.mlp(seg)
        return self.norm(x) * (1 + self.gamma(actv)) + self.beta(actv)
