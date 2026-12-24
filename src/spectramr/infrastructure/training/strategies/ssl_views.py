"""Single-image multi-view helpers shared by the DINO and SimCLR pretraining strategies.

Views are drawn on the batch's device with one batched ``grid_sample`` (random resized crop
plus flip) and per-sample photometric jitter, so the step has no host sync and no loop over
samples. The registered data transforms are TorchIO subject transforms run in the loader;
none is an SSL view augmentation, so the views are cut here from the batch the strategy gets.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from spectramr.core.module_utils import unwrap_model

from .jepa_targets import encoder_features

#: Area fraction of the source image a global / local crop covers.
GLOBAL_SCALE = (0.4, 1.0)
LOCAL_SCALE = (0.05, 0.4)
_LOG_ASPECT = math.log(4.0 / 3.0)
_BRIGHTNESS, _CONTRAST, _NOISE = 0.2, 0.4, 0.05


def random_views(
    image: torch.Tensor,
    n_views: int,
    out_size: tuple[int, int],
    scale: tuple[float, float],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """``n_views`` augmented views of every image, stacked view-major as ``(n_views * B, C, h, w)``."""
    if image.dim() != 4 or torch.is_complex(image):
        raise ValueError(f"SSL views need a real (B, C, H, W) image, got {tuple(image.shape)}")
    x = image.repeat(n_views, 1, 1, 1)
    n, dev = x.shape[0], x.device
    u = torch.rand(n, 8, device=dev, generator=generator)
    area = scale[0] + (scale[1] - scale[0]) * u[:, 0]
    ratio = torch.exp((u[:, 1] * 2 - 1) * _LOG_ASPECT)
    sx = torch.sqrt(area * ratio).clamp(max=1.0)
    sy = torch.sqrt(area / ratio).clamp(max=1.0)
    flip = torch.where(u[:, 2] < 0.5, -1.0, 1.0)
    zero = torch.zeros_like(sx)
    theta = torch.stack(
        [
            torch.stack([sx * flip, zero, (u[:, 3] * 2 - 1) * (1 - sx)], dim=1),
            torch.stack([zero, sy, (u[:, 4] * 2 - 1) * (1 - sy)], dim=1),
        ],
        dim=1,
    ).to(x.dtype)
    grid = F.affine_grid(theta, (n, x.shape[1], *out_size), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True).detach()
    contrast = torch.exp((u[:, 5] * 2 - 1) * _CONTRAST).view(n, 1, 1, 1).to(x.dtype)
    shift = ((u[:, 6] * 2 - 1) * _BRIGHTNESS).view(n, 1, 1, 1).to(x.dtype) * std
    noise = torch.randn(x.shape, device=dev, generator=generator, dtype=x.dtype)
    return (x - mean) * contrast + mean + shift + _NOISE * std * noise


def pooled_embedding(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``(N, D)`` embedding of ``x``: a vector output as is, else the pooled encoder feature map."""
    out = model(x)
    has_latent = hasattr(unwrap_model(model), "export_latent_state")
    if isinstance(out, torch.Tensor) and out.dim() == 2 and not has_latent:
        return out
    return encoder_features(model, out).mean(dim=(-2, -1))


class ProjectionHead(nn.Module):
    """Two-layer GELU MLP.

    ``with_center`` adds the DINO teacher-output centre as a buffer. ``weight_norm_last``
    weight-normalises the last layer with its gain frozen to 1 (DINOHead, Caron et al. 2021).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        with_center: bool = False,
        weight_norm_last: bool = False,
    ) -> None:
        super().__init__()
        last = nn.Linear(in_dim, out_dim)
        if weight_norm_last:
            last = weight_norm(last)
            gain = last.parametrizations.weight.original0
            gain.data.fill_(1.0)
            gain.requires_grad = False
        self.net = nn.Sequential(nn.Linear(in_dim, in_dim), nn.GELU(), last)
        if with_center:
            self.register_buffer("center", torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def frozen_copy(module: nn.Module) -> nn.Module:
    """A parameter-frozen deep copy of ``module``'s inner network."""
    copy = deepcopy(unwrap_model(module))
    for p in copy.parameters():
        p.requires_grad = False
    return copy


@torch.no_grad()
def ema_update(
    teacher: list[nn.Module],
    student: list[nn.Module],
    momentum: float,
    *,
    copy_buffers: bool = True,
) -> None:
    """``t <- m * t + (1 - m) * s`` over the paired parameters; buffers are copied unless declined.

    Buffers (BatchNorm running statistics) are copied, not averaged: they are already running
    averages of the student's activations, so averaging them again would lag the statistics
    behind the weights they normalise. Both updates are fused foreach ops.
    """
    t: list[Any] = [p for m in teacher for p in m.parameters()]
    s: list[Any] = [p.detach() for m in student for p in m.parameters()]
    tb: list[Any] = [b for m in teacher for b in m.buffers()] if copy_buffers else []
    sb: list[Any] = [b for m in student for b in m.buffers()] if copy_buffers else []
    if len(t) != len(s) or len(tb) != len(sb):
        raise RuntimeError(
            f"EMA pairs {len(t)}/{len(tb)} teacher with {len(s)}/{len(sb)} student "
            "parameters/buffers"
        )
    torch._foreach_mul_(t, momentum)
    torch._foreach_add_(t, s, alpha=1.0 - momentum)
    if tb:
        torch._foreach_copy_(tb, sb)
