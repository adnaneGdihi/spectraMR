"""Which tensors ``spectramr_io`` can serve, and the blur routed to it.

The library's ops carry no autograd and no traced-transform rule, so a graph, a ``torch.func``
or forward-AD transform, or a dtype it does not take stays on the torch body.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd import forward_ad

from spectramr.core.device_backend import backend_for

#: Real dtypes spectramr_io's percentile and 1-D filter take.
_LIBRARY_DTYPES = frozenset({torch.float32, torch.float64})


def library_serves(x: torch.Tensor, name: str) -> bool:
    """Whether ``spectramr_io``'s op ``name`` can answer for ``x`` on its own device."""
    if torch._C._functorch.maybe_current_level() is not None or forward_ad._current_level >= 0:
        return False
    # Imported here: core.quantile reaches this module while native_extension is loading.
    from spectramr_io.coverage import TENSOR_OPS

    return (
        x.dtype in _LIBRARY_DTYPES
        and x.device.type in TENSOR_OPS[name]
        and x.numel() > 0
        and not (torch.is_grad_enabled() and x.requires_grad)
    )


def separable_blur(img: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Correlate the last two axes of ``[B, C, H, W]`` with a 1-D kernel, mirrored at the edges.

    ``kernel`` is a host tensor, so handing its values to the library costs no device sync. An
    accelerator stays on torch: the library's device blur is 2-3x slower (P100, 2026-12-23).
    """
    if library_serves(img, "transform:correlate1d") and not backend_for(img.device).is_accelerator:
        from spectramr_io.dispatch import op

        weights = kernel.to(img.dtype).tolist()
        x = img.detach()
        for axis in (-1, -2):
            x = op("transform:correlate1d", x, weights=weights, axis=axis, mode="mirror")
        return x
    r, c = kernel.numel() // 2, img.shape[1]
    k = kernel.to(device=img.device, dtype=img.dtype, non_blocking=True)
    out = F.conv2d(F.pad(img, (r, r, 0, 0), mode="reflect"), k.expand(c, 1, 1, -1), groups=c)
    k_col = k.view(-1, 1).expand(c, 1, -1, 1)
    return F.conv2d(F.pad(out, (0, 0, r, r), mode="reflect"), k_col, groups=c)


__all__ = ["library_serves", "separable_blur"]
