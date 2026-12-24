"""Kernel-prediction filtering: a network predicts the averaging weights, the data supply the values.

The output is ``x_hat = W y`` with one row of ``W`` per pixel, non-negative and summing to one over
a ``window x window`` neighbourhood. When the weights are predicted from data whose noise is
independent of ``y`` (another repetition, another contrast), ``x_hat`` is linear in ``y``, so for
white noise of variance ``s2`` three quantities are exact without a clean image:

    risk       E||W y - x||^2 = E[ ||W y - y||^2 + 2 s2 tr(W) - N s2 ]      (Mallows' C_L)
    variance   Var(x_hat_i | W) = s2 * sum_j W_ij^2
    response   a feature ``s`` added to ``y`` changes the output by exactly ``W s``.

Taps that fall outside the image are excluded before the softmax, so each row sums to one over
measured pixels only and the three identities hold at the border as well.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _valid_taps(height: int, width: int, window: int, like: torch.Tensor) -> torch.Tensor:
    """``[1, window**2, H, W]`` boolean mask of the taps that land inside the image."""
    ones = torch.ones(1, 1, height, width, device=like.device, dtype=like.dtype)
    return F.unfold(ones, window, padding=window // 2).view(1, window * window, height, width) > 0


def kernel_weights(logits: torch.Tensor, window: int) -> torch.Tensor:
    """Row-stochastic weights ``[B, window**2, H, W]`` from logits of the same shape."""
    if window % 2 == 0 or window < 1:
        raise ValueError(f"window must be odd and positive, got {window}")
    if logits.dim() != 4 or logits.shape[1] != window * window:
        raise ValueError(
            f"logits must be [B, {window * window}, H, W] for window={window}, got {tuple(logits.shape)}"
        )
    valid = _valid_taps(logits.shape[2], logits.shape[3], window, logits)
    return torch.softmax(logits.masked_fill(~valid, float("-inf")), dim=1)


def apply_kernel(weights: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """Filter ``image`` ``[B, C, H, W]`` (real) with one kernel per pixel, shared across channels."""
    if image.is_complex():
        raise ValueError(
            "apply_kernel takes real tensors; interleave real and imaginary parts as channels"
        )
    batch, channels, height, width = image.shape
    taps = weights.shape[1]
    window = round(taps**0.5)
    if window * window != taps or weights.shape[0] != batch or weights.shape[2:] != image.shape[2:]:
        raise ValueError(f"weights {tuple(weights.shape)} do not match image {tuple(image.shape)}")
    patches = F.unfold(
        image.reshape(batch * channels, 1, height, width), window, padding=window // 2
    )
    patches = patches.view(batch, channels, taps, height, width)
    return (weights.unsqueeze(1) * patches).sum(dim=2)


def noise_gain(weights: torch.Tensor) -> torch.Tensor:
    """``sum_j W_ij^2`` per pixel, ``[B, H, W]``: output variance over input noise variance."""
    return weights.square().sum(dim=1)


def centre_weight(weights: torch.Tensor) -> torch.Tensor:
    """The diagonal of ``W`` per pixel, ``[B, H, W]``; its sum is ``tr(W)``."""
    return weights[:, weights.shape[1] // 2]


def mallows_risk(
    filtered: torch.Tensor,
    noisy: torch.Tensor,
    weights: torch.Tensor,
    noise_variance: float | torch.Tensor,
) -> torch.Tensor:
    """Unbiased per-element estimate of ``E|W y - x|^2`` for white noise of known variance.

    Valid only when ``weights`` were computed from data independent of the noise in ``noisy``.
    ``noise_variance`` is a scalar or one value per channel of ``noisy``.
    """
    s2 = torch.as_tensor(noise_variance, device=noisy.device, dtype=noisy.dtype)
    if s2.dim() > 1 or (s2.dim() == 1 and s2.numel() != noisy.shape[1]):
        raise ValueError(f"noise_variance must be a scalar or have {noisy.shape[1]} entries")
    return (filtered - noisy).square().mean() + s2.mean() * (
        2.0 * centre_weight(weights).mean() - 1.0
    )


class KernelPredictionHead(nn.Module):
    """Turn ``window**2`` logit channels into a filtered image and the weights that produced it."""

    def __init__(self, window: int = 9) -> None:
        super().__init__()
        if window % 2 == 0 or window < 1:
            raise ValueError(f"window must be odd and positive, got {window}")
        self.window = window

    @property
    def logit_channels(self) -> int:
        return self.window * self.window

    def forward(
        self, logits: torch.Tensor, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = kernel_weights(logits, self.window)
        return apply_kernel(weights, image), weights
