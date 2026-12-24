r"""Reconstruction error on the unmeasured k-space, split into frequency bands.

``null_band_energy_deficit`` says how much of the missing energy came back, over
the whole unacquired band at once. That band's energy sits at its low-|k| end,
so the number cannot tell a model that restores structure at every frequency
from one that restores the low frequencies and blurs the rest.

These metrics sort each sample's unmeasured bins by radial :math:`|k|` and split
them into three bands of equal count, ``inner``, ``middle`` and ``outer``:

.. math::

    e_b = \frac{\lVert (\mathbf{F}\hat{\mathbf{x}} - \mathbf{F}\mathbf{x})_{B_b} \rVert_2}
               {\lVert (\mathbf{F}\mathbf{x})_{B_b} \rVert_2}

where :math:`B_b` is the band's set of unmeasured bins. An exact reconstruction
scores 0. On single-coil data a zero-filled one scores 1.0 in every band, so
``1 - e_b`` is the fraction of that band's missing content recovered; on
multi-coil data the bands are taken on SENSE-combined images, whose zero-filled
spectrum already carries energy there (the combine is a k-space convolution with
the coil-map spectra), so the zero-filled score is not 1.0 and the
``val_zf_delta_null_band_nrmse_*`` columns are the interpretable form. ``outer``
is the highest-frequency third of what the mask left out.

"Unmeasured" means acquirable and not measured: a phase-encode line the scanner
never wrote is not in any band (see ``nr_consistency``). Each band's value is
the ratio of sums over the batch; a band with no target energy is NaN.

The bands follow the mask rather than fixed radii. A fixed-radius shell is empty
whenever a dense calibration core or a variable-density mask measures all of it
-- on the cohort's ladder the innermost fixed shells hold no unmeasured bin at
2x -- and an empty shell has no score. Every accelerated rung leaves unmeasured
bins, so every band here holds a third of them and always has a value. Like the
deficit, the images are reduced to one channel first.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.nr_consistency import _acquirable_plane, _null_band_spectrum
from spectramr.core.metrics.registry import register_metric
from spectramr.core.rank_select import argsort

NAN = float("nan")

#: ``(name, band index)``; band 0 holds the unmeasured bins nearest the centre.
BANDS: tuple[tuple[str, int], ...] = (
    ("null_band_nrmse_inner", 0),
    ("null_band_nrmse_middle", 1),
    ("null_band_nrmse_outer", 2),
)
NUM_BANDS = len(BANDS)


def _radius(height: int, width: int, device: torch.device) -> Tensor:
    ky = torch.arange(height, device=device, dtype=torch.float32) - height // 2
    kx = torch.arange(width, device=device, dtype=torch.float32) - width // 2
    return torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _radius_order(height: int, width: int, device: torch.device) -> Tensor:
    """``[H*W]`` flat bin indices by increasing radius, ties by index; read-only."""
    return argsort(_radius(height, width, device).flatten())


def _unmeasured(mask: Tensor, batch: int, height: int, width: int, device: torch.device) -> Tensor:
    """``[B, H, W]`` bool of the bins no channel measured."""
    m = mask.real if torch.is_complex(mask) else mask
    m = m.to(device=device, dtype=torch.float32)
    while m.dim() < 4:
        m = m.unsqueeze(0)
    return (m.amax(dim=1) <= 0).expand(batch, height, width)


def band_ratios(
    prediction: Tensor, target: Tensor, mask: Tensor, acquirable: Tensor | None = None
) -> Tensor:
    """``[NUM_BANDS]`` device tensor of the per-band NRMSE over the batch.

    Error and target energy are summed per band over the batch, then divided. Each
    sample's unmeasured acquirable bins are ranked by radius (ties by flat index) and cut
    into ``NUM_BANDS`` equal-count runs, the first ``n % NUM_BANDS`` one bin longer, as
    ``torch.tensor_split`` cuts them. ``acquirable`` is the ``[B, H, W]`` plane from the
    per-coil target; without it every unmeasured bin counts. A band with no target energy
    is NaN.
    """
    k_pred = _null_band_spectrum(prediction, "prediction")
    k_tgt = _null_band_spectrum(target, "target")
    batch, _, height, width = k_tgt.shape
    acq = _acquirable_plane(acquirable)
    unmeasured = _unmeasured(mask, batch, height, width, k_tgt.device)
    if acq is not None:
        unmeasured = unmeasured & (acq[:, 0] > 0)
    # One stable sort of the radius serves every sample: restricting it keeps the order.
    order = _radius_order(height, width, k_tgt.device)
    selected = unmeasured.reshape(batch, -1)[:, order]
    rank = selected.cumsum(dim=1) - 1
    count = selected.sum(dim=1, keepdim=True)
    base, extra = count // NUM_BANDS, count % NUM_BANDS
    edges = torch.cumsum(
        torch.cat([base + (extra > b).to(base.dtype) for b in range(NUM_BANDS - 1)], dim=1), dim=1
    )
    band = (rank[:, :, None] >= edges[:, None, :]).sum(dim=2)
    band = torch.where(selected, band, NUM_BANDS)  # unselected bins go to a dump slot
    err = (k_pred - k_tgt)[:, 0].abs().pow(2).reshape(batch, -1)[:, order]
    ref = k_tgt[:, 0].abs().pow(2).reshape(batch, -1)[:, order]
    sums = torch.zeros(2, NUM_BANDS + 1, device=k_tgt.device, dtype=err.dtype)
    flat_band = band.flatten()
    sums[0].scatter_add_(0, flat_band, torch.where(selected, err, 0).flatten())
    sums[1].scatter_add_(0, flat_band, torch.where(selected, ref, 0).flatten())
    err_sum, ref_sum = sums[0, :NUM_BANDS], sums[1, :NUM_BANDS]
    # A band with no target energy holds no missing content to score: NaN, not 0.
    return torch.where(ref_sum > 0, (err_sum / ref_sum.clamp_min(1e-30)).sqrt(), NAN)


def band_errors(
    prediction: Tensor, target: Tensor, mask: Tensor, acquirable: Tensor | None = None
) -> list[float]:
    """:func:`band_ratios` as floats (one host transfer)."""
    values: list[float] = band_ratios(prediction, target, mask, acquirable).tolist()
    return values


def _shared_ratios(
    prediction: Tensor, target: Tensor, mask: Tensor, acquirable: Tensor | None
) -> Tensor:
    """:func:`band_ratios`, taken once for the three band metrics."""
    return memo(
        "null_band_ratios",
        lambda: band_ratios(prediction, target, mask, acquirable),
        prediction,
        target,
        mask,
        acquirable,
    )


class _NullBandNRMSE:
    """NRMSE of one equal-count band of the unmeasured bins (↓, full-reference)."""

    band: int = 0
    metric_name: str = ""

    @property
    def name(self) -> str:
        return self.metric_name

    higher_is_better = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float | Tensor:
        ctx = resolve_context(context, kwargs)
        # Without a mask there is no unmeasured band; the validation seam always
        # supplies one, and the context-free pass's nan is overwritten there.
        if target is None or not ctx.has("mask") or ctx.mask is None:
            return NAN
        pred_shape = _null_band_spectrum(prediction, "prediction").shape
        if pred_shape != _null_band_spectrum(target, "target").shape:
            return NAN
        # A 0-d device tensor: the computer defers it into its single fused host transfer.
        return _shared_ratios(prediction, target, ctx.mask, ctx.acquirable)[self.band]


def _register(name: str, band: int) -> type:
    cls = type(
        f"NullBandNRMSE_{name.rsplit('_', 1)[-1]}",
        (_NullBandNRMSE,),
        {"band": band, "metric_name": name, "__doc__": _NullBandNRMSE.__doc__},
    )
    register_metric(name, requires_reference=True, needs=("mask",), direction="lower")(cls)
    return cls


BAND_METRICS: dict[str, type] = {name: _register(name, band) for name, band in BANDS}

__all__ = ["BANDS", "BAND_METRICS", "NUM_BANDS", "band_errors", "band_ratios"]
