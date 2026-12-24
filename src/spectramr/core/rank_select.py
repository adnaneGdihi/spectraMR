"""Rank selection for every layer: spectramr_io's ``select:topk``/``select:kthvalue``/``select:argsort``.

One tie rule on CPU and CUDA: equal values keep index order (lower index first), NaN ranks above
``+inf``, and ``-0.0`` ties ``0.0`` in the sort keys only. The ops refuse a tensor that requires
grad, so an autograd path keeps its torch call. Bound once here, through the one import of the
extension (``native_extension``), so a build without the ops fails at import, not mid-run.
"""

from __future__ import annotations

import torch

from spectramr.core import native_extension

_selection = native_extension.extension_submodule(
    "rank selection", "selection", ("topk", "kthvalue", "argsort")
)

_native = native_extension.extension_for("rank selection of one scalar", ("kth_value",))
_HOST_DTYPES = (torch.float32, torch.float64)

topk = _selection.topk
kthvalue = _selection.kthvalue
argsort = _selection.argsort


def kth_scalar(x: torch.Tensor, k: int) -> float:
    """The ``k``-th smallest (1-based) of every element of ``x``, as a Python float; NaN ranks last.

    A graph-free float32/float64 CPU tensor takes the host kernel directly; any other goes through
    ``kthvalue``. The value does not depend on the tie rule.
    """
    if x.device.type == "cpu" and x.dtype in _HOST_DTYPES and not x.requires_grad:
        return float(_native.kth_value(x.detach().reshape(-1).contiguous().numpy(), int(k)))
    return float(kthvalue(x.detach().reshape(-1), int(k)))


__all__ = ["argsort", "kth_scalar", "kthvalue", "topk"]
