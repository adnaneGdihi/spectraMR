"""Per-sample data-consistency residual sums, the one kernel behind kappa and ndcr (U1)."""

import torch
from torch import Tensor

#: Added to the denominator's root, as in ``kappa_residual`` and ``ndcr``.
SCORE_EPS = 1e-8


def _squared_sum(x: Tensor) -> Tensor:
    if torch.is_complex(x):
        x = torch.view_as_real(x)
    flat = x.reshape(x.shape[0], -1) if x.dim() > 1 else x.reshape(1, -1)
    return torch.einsum("bi,bi->b", flat, flat)  # one BLAS dot per sample, no temporaries


def dc_residual_sums(k_pred: Tensor, y: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor]:
    """Per-sample squared sums ``(num2, den2)``, each ``[B]``, over all non-batch dims.

    ``num2 = sum |M(k_pred - y)|^2`` and ``den2 = sum |M y|^2`` pool every slice, coil and
    pixel of one sample, so ``kappa_residual == sqrt(num2) / (sqrt(den2) + eps)`` and the
    batch-pooled ``ndcr`` is ``sqrt(num2.sum()) / (sqrt(den2.sum()) + eps)``. ``mask=None``
    means fully sampled; a complex mask contributes its real part.

    REQ-ID: U1. Cost class: per step on device, two fused reductions, no host sync.
    """
    resid = k_pred - y
    if mask is not None:
        m = mask.real if torch.is_complex(mask) else mask
        resid = resid * m
        y = y * m
    return _squared_sum(resid), _squared_sum(y)


def residual_ratio(num2: Tensor, den2: Tensor, eps: float = SCORE_EPS) -> Tensor:
    """``sqrt(num2) / (sqrt(den2) + eps)``: the score the fit, the predict gate and ``ndcr`` share."""
    return torch.sqrt(num2) / (torch.sqrt(den2) + eps)
