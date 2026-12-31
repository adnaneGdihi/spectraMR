r"""Slope of a guide contrast's increment against the target's unmeasured k-space.

At one validation rung with mask :math:`M`, let :math:`f_1` and :math:`f_0` be the generator's
pre-DC proposals conditioned on the guide :math:`g` and on a placebo guide :math:`g'`, with the
same timestep, mask, coil maps and conditioning, and :math:`u=f_1-f_0`. With :math:`t` the
target per-coil k-space and :math:`\langle a,b\rangle_j=\operatorname{Re}\sum_{k\in\Omega_j}
\bar a_k b_k` over coils and the acquirable bins of ring :math:`j` that :math:`M` did **not**
measure,

.. math::

    \rho_j = \frac{\langle u,\; t-f_0\rangle_j}{\langle u,\; u\rangle_j}.

This is the least-squares gain on the guide's increment. The target's noise on unmeasured bins
is independent of :math:`y_M`, :math:`g` and :math:`g'`, so it does not bias the slope and no
noise level is needed. It is measured against the placebo proposal :math:`f_0`, so read it as
follows. The guided proposal has lower expected error than the placebo one exactly when
:math:`\rho>1/2`, because :math:`\|t-f_0\|^2-\|t-f_1\|^2=\|u\|^2(2\rho-1)`. A guide that
carries nothing about the target reads :math:`\|d'\|^2/(\|d\|^2+\|d'\|^2)`, with :math:`d` and
:math:`d'` the guided and placebo increments over an unguided proposal: 1/2 at equal strength,
and anything from 0 to 1 otherwise. Two-sided: the registered direction ("higher") is nominal,
report it and never select on it. A ring whose increment is at rounding level (a generator that
ignores the reference) or that has no unmeasured bin reads NaN.

``ring_guide_error_gap_*`` has a fixed zero and is the column to read first:

.. math::

    \gamma_j = \frac{\|t-f_0\|_j^2 - \|t-f_1\|_j^2}{\|t-f_0\|_j^2}
             = \frac{(2\rho_j-1)\,\|u\|_j^2}{\|t-f_0\|_j^2}.

It is the relative squared error the subject's guide saves over the placebo: positive exactly
when the guide helps more, 0 when the reference is ignored. The target's noise adds to the
denominator only, so it shrinks the value and keeps its sign.

The placebo is the reference rolled by half the validation batch, not a zero tensor:
no arm trains with reference dropout, so a zero guide is out of distribution. The value is
therefore "this slice's guide helps beyond another slice's guide". With one volume per batch
the placebo is a slice of the same subject, half the volume away.

``ring_guide_gain_<ring>_unmeasured`` for the rings ``mid1``, ``mid2``, ``high`` and ``outer``
of :func:`~spectramr.core.metrics.ring_power.ring_partition`. :math:`f_1` is ``pred_kspace``,
:math:`f_0` is ``pred_null_guide``. A pass value is a ratio of sums (``pooled_ratio``). The
rings, the unmeasured split and the placebo are constants, not knobs.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from spectramr.core.metrics.acquired_bin_error import _measured, shared_acquirable_bins
from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.heldout_ring_judge import SLICES_KEY, ratio_value
from spectramr.core.metrics.input_noise_gain import GAIN_RINGS, gain_ring_sums
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.registry import register_metric

NAN = float("nan")
STEM = "ring_guide_gain"
GAP_STEM = "ring_guide_error_gap"
#: Of ``|t - f0|^2``: an increment below it is float32 rounding, not a guide's effect.
ROUNDING = 1e-10
#: What the metric reads off the context, besides the prediction and the target.
NEEDS: tuple[str, ...] = ("pred_kspace", "mask", "pred_null_guide")


def guide_gain_statistics(first: Tensor, null: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """``[3, len(GAIN_RINGS)]`` batch sums of :math:`\\langle u, t-f_0\\rangle`,
    :math:`\\langle u,u\\rangle` and :math:`\\|t-f_0\\|^2` per ring over the unmeasured
    acquirable bins; the first two are 0 where the increment is at rounding level."""
    f1, f0 = _as_complex_image(first), _as_complex_image(null)
    t = _as_complex_image(target)
    if not (f1.shape == f0.shape == t.shape):
        raise ValueError(
            f"{STEM}: prediction {tuple(f1.shape)}, pred_null_guide {tuple(f0.shape)} and "
            f"target {tuple(t.shape)} must share one layout."
        )
    u, residual = f1 - f0, t - f0
    planes = [
        (u.conj() * residual).real.sum(dim=1),
        (u.real.square() + u.imag.square()).sum(dim=1),
        (residual.real.square() + residual.imag.square()).sum(dim=1),
    ]
    cross, energy, error = gain_ring_sums(planes, shared_acquirable_bins(t) & ~_measured(mask, t))
    moved = energy > ROUNDING * error
    return torch.stack([torch.where(moved, cross, 0), torch.where(moved, energy, 0), error])


def _statistics(name: str, prediction: Tensor, target: Tensor, ctx: MetricContext) -> Tensor:
    missing = [f for f in NEEDS[1:] if getattr(ctx, f) is None]
    if missing:
        raise ValueError(
            f"{name} needs MetricContext {missing}: the diffusion cold-cascade validation "
            "supplies them from a second forward on a placebo guide."
        )
    held = (prediction, ctx.pred_null_guide, target, ctx.mask)
    return memo("guide_gain_statistics", lambda: guide_gain_statistics(*held), *held)


def _gain_terms(cross: Tensor, energy: Tensor, error: Tensor) -> tuple[Tensor, Tensor]:
    return cross, energy


def _gap_terms(cross: Tensor, energy: Tensor, error: Tensor) -> tuple[Tensor, Tensor]:
    return 2 * cross - energy, error


#: ``{stem: (cross, energy, error) -> (numerator, denominator)}``.
_TERMS = {STEM: _gain_terms, GAP_STEM: _gap_terms}


class _GuideGain:
    """One ring's guide gain or error gap on the unmeasured bins (see the module docstring)."""

    ring: int = 0
    terms: Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]
    metric_name: str = ""
    higher_is_better: bool = True

    @property
    def name(self) -> str:
        return self.metric_name

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> Tensor | float:
        ctx = resolve_context(context, kwargs)
        # A context-free (image) pass has no per-coil k-space; the k-space seam owns the value.
        if not ctx.has("pred_kspace") or target is None:
            return NAN
        num, den = self.terms(*_statistics(self.metric_name, prediction, target, ctx)[:, self.ring])
        return ratio_value(num, den, False)


def _register(stem: str, ring_name: str, ring: int) -> type[_GuideGain]:
    name = f"{stem}_{ring_name}_unmeasured"
    attrs = {
        "ring": ring,
        "metric_name": name,
        "terms": staticmethod(_TERMS[stem]),
        "__doc__": _GuideGain.__doc__,
    }
    cls = type(f"GuideGain_{name}", (_GuideGain,), attrs)
    register_metric(name, requires_reference=True, needs=NEEDS, direction="higher")(cls)
    return cls


#: ``{name: class}``; the diffusion k-space seam routes them and runs the placebo forward.
GUIDE_GAIN_METRICS: dict[str, type[_GuideGain]] = {
    f"{stem}_{ring_name}_unmeasured": _register(stem, ring_name, column)
    for stem in _TERMS
    for column, (ring_name, _) in enumerate(GAIN_RINGS)
}

#: ``{name: False}``: pooled as a plain ratio of sums (``pooled_ratio``).
POOLED_GUIDE_GAIN: dict[str, bool] = dict.fromkeys(GUIDE_GAIN_METRICS, False)


def guide_gain_sum_columns(
    names: tuple[str, ...] | list[str],
    prediction: Tensor,
    target: Tensor,
    context: MetricContext,
) -> dict[str, Tensor]:
    """``<name>_num`` / ``<name>_den`` per scored slice for the guide-gain names in ``names``."""
    wanted = [n for n in names if n in GUIDE_GAIN_METRICS]
    if not wanted:
        return {}
    slices = prediction.shape[0]
    sums = _statistics(wanted[0], prediction, target, context) / slices
    out = {SLICES_KEY: torch.full((), float(slices), device=prediction.device)}
    for name in wanted:
        metric = GUIDE_GAIN_METRICS[name]
        num, den = metric.terms(*sums[:, metric.ring])
        out[f"{name}_num"], out[f"{name}_den"] = num, den
    return out


__all__ = [
    "GUIDE_GAIN_METRICS",
    "POOLED_GUIDE_GAIN",
    "guide_gain_statistics",
    "guide_gain_sum_columns",
]
