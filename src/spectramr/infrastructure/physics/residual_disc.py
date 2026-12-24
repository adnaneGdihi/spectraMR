"""The one owner of "move each measured residual into its noise disc".

Two DC layers bound the residual ``k_pred - y`` of a measured bin: the isotropic
``trust_radius`` disc of :class:`~spectramr.infrastructure.physics.data_consistency.NoiseAdaptiveDataConsistency`
(``|k - y| <= c * sigma`` per coil) and the whitened guard of
:class:`~spectramr.infrastructure.physics.whitened_guard_dc.WhitenedGuardDataConsistency`
(``|(L^-1 (k - y))_c| <= c * sigma`` per whitened channel). The isotropic disc is the
``L = I`` case, so both go through :func:`project_residual`.
"""

from __future__ import annotations

import torch
from torch import Tensor


def project_residual(
    k_pred: Tensor,
    y: Tensor,
    radius: Tensor,
    unwhiten: Tensor | None = None,
    *,
    whiten: Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Clamp each channel of the (optionally whitened) residual to ``radius``.

    Args:
        k_pred: Complex prediction ``[B, C, H, W]``.
        y: Complex measurement, same shape.
        radius: Disc radius in ``y``'s units, broadcastable to ``k_pred`` (``[B, 1, 1, 1]``).
        unwhiten: Invertible ``[C, C]`` ``L`` with ``Sigma = L L^H`` up to the ``radius``
            scale (a Cholesky factor, or one with its rows permuted with the coils).
            ``None`` is the isotropic disc ``L = I``.
        whiten: ``L^-1`` when the caller has it cached; inverted here otherwise.
        eps: Floor on the residual magnitude before it divides the radius.

    Returns:
        ``(k, bind)``: the projected k-space and the bool ``[B, C, H, W]`` map of the
        channels whose residual exceeded ``radius``. Every bin is projected; the caller
        restricts the result to the measured support.
    """
    offset = k_pred - y
    if unwhiten is None:
        magnitude = offset.abs()
        shrink = (radius / magnitude.clamp_min(eps)).clamp(max=1.0)
        # Unclamped bins return k_pred itself; y + (k_pred - y) is off by rounding.
        return torch.where(shrink < 1.0, y + offset * shrink, k_pred), magnitude > radius
    if unwhiten.shape != (k_pred.shape[-3], k_pred.shape[-3]):
        raise ValueError(
            f"unwhiten is {tuple(unwhiten.shape)}, but the k-space carries {k_pred.shape[-3]} coils."
        )
    unwhiten = unwhiten.to(offset.dtype)
    if whiten is None:
        whiten = torch.linalg.inv_ex(unwhiten).inverse  # inv_ex: no error-check host sync
    whiten = whiten.to(offset.dtype)
    w = _mix(whiten, offset)
    magnitude = w.abs()
    shrink = (radius / magnitude.clamp_min(eps)).clamp(max=1.0)
    # Rebuilt from y on binding bins (k_pred + correction cancels to ~1e-7 |k_pred|), and
    # k_pred itself, bit-exact, on bins where no channel binds.
    binding = (shrink < 1.0).any(dim=-3, keepdim=True)
    return torch.where(binding, y + _mix(unwhiten, w * shrink), k_pred), magnitude > radius


def _mix(matrix: Tensor, k: Tensor) -> Tensor:
    """``matrix @ k`` along the coil axis ``-3``: one batched ``C x C`` product per bin."""
    return torch.einsum("ij,...jhw->...ihw", matrix, k)


__all__ = ["project_residual"]
