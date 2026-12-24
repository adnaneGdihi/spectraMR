r"""Checkpoint selector for the deterministic-mean arms, built from the held-out judge.

``heldout_slope_dev_unmeasured`` is the mean over the rings mid1, mid2 and high of
:math:`|b_j - 1|`, with :math:`b_j=\langle z,y_a\rangle_j/P_j(z)` the held-out slope on the
unmeasured acquirable bins of ring :math:`j` (``heldout_ring_judge``). Lower is better; the
posterior mean scores about 0 in every ring.

Why the slope and not the unsupported power :math:`U_j`: for :math:`z=c\,m`, :math:`b_j=1/c`, so
:math:`|b_j-1|` penalises shrinkage (:math:`c<1`, blur) and over-commitment (:math:`c>1`) alike,
while :math:`U_j\propto c^2-c` is negative for every :math:`c<1` and would select the blurriest
checkpoint. Why per ring and not one ratio over the three: a ring that over-commits and a ring that
shrinks cancel in a pooled slope, and the low-power high ring would barely count.

Each ring's slope is the ratio of its pass-pooled sums, so the pass value reads the constituents'
``_num``/``_den`` columns (``pooled_ratio``), never a mean of per-batch ratios. The value is NaN
when any ring is NaN: a ring with unmeasured bins but no prediction power there has no slope, and
dropping it from the mean would reward the arm for emptying that ring. On the cohort's
``density_nested`` masks (256x256, 195 acquired PE lines, seeds 0/1/7/42) every ring keeps
unmeasured bins at the validation rungs 2/8/32 (fewest: 265 in mid1 at 2x), so NaN there means a
dead ring or a pass with no sample carrying ``heldout_b`` (FLAIR-only); early stopping skips a
NaN pass. A mask family that closes a ring at a rung makes every pass NaN: check before selecting
on it. The noise floor of :math:`|\hat b_j - 1|` grows as
:math:`P_j(z)` falls, most in the high ring; the three constituent columns say which ring drives
a selection.
"""

from __future__ import annotations

import torch
from torch import Tensor

from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.heldout_ring_judge import (
    HELDOUT_RING_METRICS,
    NAN,
    _checked,
    judge_value,
)
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.ring_power import RINGS, SPLITS

SELECTOR_NAME = "heldout_slope_dev_unmeasured"
_UNMEASURED = dict(SPLITS)["unmeasured"]

#: ``{composite: the pooled judge names it averages}``; ``pooled_ratio`` finalises these.
COMPOSITES: dict[str, tuple[str, ...]] = {
    SELECTOR_NAME: tuple(f"ring_heldout_slope_dev_{ring}_unmeasured" for ring, _ in RINGS),
}
if not all(n in HELDOUT_RING_METRICS for c in COMPOSITES.values() for n in c):
    raise ImportError("a composite names a held-out judge metric that is not registered")


def with_constituents(names: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """``names`` plus every constituent of a composite in it, so its sums are emitted."""
    out = dict.fromkeys(names)
    for name in names:
        out.update(dict.fromkeys(COMPOSITES.get(name, ())))
    return tuple(out)


@register_metric(
    SELECTOR_NAME,
    requires_reference=False,
    needs=("pred_kspace", "mask", "heldout_a", "heldout_b"),
    direction="lower",
)
class HeldoutSlopeDeviationSelector:
    """Mean over mid1/mid2/high of ``|slope - 1|`` on unmeasured bins; NaN if any ring is."""

    name = SELECTOR_NAME
    higher_is_better = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> Tensor | float:
        del target
        ctx = resolve_context(context, kwargs)
        if not ctx.has("pred_kspace"):
            return NAN
        sums = _checked(SELECTOR_NAME, "slope_dev", prediction, ctx)
        per_ring = torch.stack(
            [judge_value(sums, "slope_dev", _UNMEASURED, ring) for _, ring in RINGS]
        )
        return per_ring.mean()  # NaN when any ring is NaN, by design


__all__ = ["COMPOSITES", "SELECTOR_NAME", "HeldoutSlopeDeviationSelector", "with_constituents"]
