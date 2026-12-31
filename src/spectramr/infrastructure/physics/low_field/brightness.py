"""One image with the brightness scale of another image of the same head."""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["brightness_as", "inside_head"]

_KNOTS = 128
#: Share of the 99th percentile above which a pixel is head.
_HEAD = 0.15
#: How far a pixel lies from the edge of the head to count as brain and not as scalp.
_SCALP_MM = 17.0


def inside_head(image: torch.Tensor, pixel_mm: float) -> torch.Tensor:
    """Weights of ``[H, W]``: 1 well inside the head, 0.001 elsewhere in it, 0 in air.

    The small weight decides only in a slice without an inside, such as the top of the head.
    """
    head = (image > _HEAD * torch.quantile(image.flatten(), 0.99)).float()
    half = max(1, round(_SCALP_MM / pixel_mm))
    # Summed rows, then columns: the square's mean without its area in work.
    near = F.avg_pool2d(head[None, None], (2 * half + 1, 1), 1, (half, 0))
    near = F.avg_pool2d(near, (1, 2 * half + 1), 1, (0, half))[0, 0]
    return head * torch.where(near > 0.99, 1.0, 1e-3)


def brightness_as(
    image: torch.Tensor, source: torch.Tensor, seen: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``image`` through the rising curve that gives ``source`` the distribution of ``seen``.

    Both distributions are those of the pixels under ``weight``. They need no exact alignment, which
    a mean of ``seen`` at each brightness does: a shift of a few mm greys it. The order of the
    tissues in brightness is kept. Beyond the last knot the curve goes on in proportion.
    """
    q = torch.linspace(0.002, 0.998, _KNOTS, device=image.device, dtype=image.dtype)
    x, y = (_quantiles(v, weight, q) for v in (source, seen))
    x, y = (F.pad(v, (1, 0)) for v in (x, y))
    at = torch.searchsorted(x, image.contiguous()).clamp(1, _KNOTS)
    tiny = torch.finfo(x.dtype).tiny
    share = (image - x[at - 1]) / (x[at] - x[at - 1]).clamp_min(tiny)
    curve = torch.lerp(y[at - 1], y[at], share.clamp(0.0, 1.0))
    return curve * (image / x[-1].clamp_min(tiny)).clamp_min(1.0)


def _quantiles(values: torch.Tensor, weight: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    ordered, order = values.flatten().sort()
    below = weight.flatten()[order].cumsum(0)
    return ordered[torch.searchsorted(below, q * below[-1]).clamp_max(ordered.numel() - 1)]
