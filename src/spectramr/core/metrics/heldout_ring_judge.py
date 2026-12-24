r"""Ring-wise judge of a k-space reconstruction against repetitions it never read.

With :math:`\langle u,v\rangle_j=\operatorname{Re}\sum_{k\in j}\bar u_k v_k` over the bins of
ring :math:`j` (coil-summed, sample-summed) and :math:`P_j(z)=\langle z,z\rangle_j`, let
:math:`y_a, y_b` be two repetitions of the slice that the estimator :math:`z` did not read,
:math:`y=x+n` with independent zero-mean noise. Then :math:`\mathbb E\langle z,y_a\rangle_j=
\mathbb E\langle z,x\rangle_j` and :math:`\mathbb E\langle y_a,y_b\rangle_j=P_j(x)` (identity I1).

``ring_heldout_slope_<ring>_<split>``
    :math:`b_j=\langle z,y_a\rangle_j/P_j(z)`: 1 for the posterior mean, below 1 for output the
    held-out acquisition does not confirm (fabrication, retained input noise), above 1 for
    shrinkage. Two-sided: report it, never select on it.
``ring_unsupported_power_<ring>_<split>``
    :math:`U_j=(P_j(z)-\langle z,y_a\rangle_j)/\langle y_a,y_b\rangle_j`: 0 for the posterior mean,
    :math:`V_j/P_j(x)` for an exact posterior sample, large for spectrum-matched texture.
``ring_power_over_signal_<ring>_<split>``
    :math:`P_j(z)/\langle y_a,y_b\rangle_j`: 1 for an exact sample, below 1 for the mean.
    Two-sided: report it, never select on it.
``ring_heldout_slope_dev_*`` and ``ring_power_over_signal_dev_*``
    :math:`|r-1|` of the two above, lower is better: the selectable forms.

Every kind pools only the samples whose ``heldout_b_present`` is set (three or more
repetitions). On a 2-repetition group (M4Raw FLAIR) the one held-out repetition is the
``rep_pair`` validation target, which the checkpoint selector reads, so FLAIR has no
independent judge and contributes nothing; a pass with no eligible sample reads NaN.

Each value is a ratio of sums over its eligible samples, NaN when the denominator is not
positive. :func:`judge_sum_columns` gives ``<name>_num`` and ``<name>_den`` per scored slice so
a validation pass pools them (``pooled_ratio``) instead of averaging per-batch ratios.
Rings and the split are ``ring_power``'s. The acquirable bins are the plane the caller computed
once for every metric of the pass (``MetricContext.acquirable``, read off the per-coil target),
so the judge and the null-band family count the same bins.
"""

from __future__ import annotations

import torch
from torch import Tensor

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.heldout_ring_judge_sums import judge_statistics
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.ring_power import RINGS, SPLITS

NAN = float("nan")
#: The column :func:`judge_sum_columns` adds beside the sums: slices scored in the batch, the
#: weight a per-rung row needs to pool them (``pooled_ratio``).
SLICES_KEY = "heldout_judge_slices"

#: ``kind -> (name stem, higher_is_better, deviation from 1)``. The raw slope and power ratio
#: are two-sided; their registered "higher" is nominal (report only).
KINDS: dict[str, tuple[str, bool, bool]] = {
    "slope": ("ring_heldout_slope", True, False),
    "unsupported": ("ring_unsupported_power", False, False),
    "power": ("ring_power_over_signal", True, False),
    "slope_dev": ("ring_heldout_slope_dev", False, True),
    "power_dev": ("ring_power_over_signal_dev", False, True),
}


def judge_parts(sums: Tensor, kind: str, split: int, ring: int) -> tuple[Tensor, Tensor]:
    """``(numerator, denominator)`` of ``kind`` for one ring and split."""
    if kind not in KINDS:
        raise ValueError(f"unknown judge kind {kind!r}; known: {sorted(KINDS)}")
    base = kind.removesuffix("_dev")
    p_z, z_a, a_b, _ = sums[split, :, ring]
    if base == "slope":
        return z_a, p_z
    if base == "unsupported":
        return p_z - z_a, a_b
    return p_z, a_b


def ratio_value(num: Tensor, den: Tensor, deviation: bool) -> Tensor:
    """``num / den`` (or ``|num / den - 1|``), NaN unless ``den > 0``; one owner of the rule."""
    defined = den > 0
    ratio = num / torch.where(defined, den, torch.ones_like(den))
    return torch.where(defined, (ratio - 1).abs() if deviation else ratio, NAN)


def judge_value(sums: Tensor, kind: str, split: int, ring: int) -> Tensor:
    """One ring's 0-dim value of ``kind`` from :func:`judge_statistics`."""
    num, den = judge_parts(sums, kind, split, ring)
    return ratio_value(num, den, KINDS[kind][2])


def _shared_statistics(ctx: MetricContext, prediction: Tensor) -> Tensor:
    """``judge_statistics``, taken once for every judge name of the pass."""
    held = (ctx.heldout_a, ctx.heldout_b, ctx.mask, ctx.heldout_b_present, ctx.acquirable)
    return memo(
        "judge_statistics",
        lambda: judge_statistics(
            prediction, *held[:3], present=ctx.heldout_b_present, acquirable=ctx.acquirable
        ),
        prediction,
        *held,
    )


def _checked(name: str, kind: str, prediction: Tensor, ctx: MetricContext) -> Tensor:
    """The shared sums once ``ctx`` carries what ``kind`` reads in the prediction's shape."""
    del kind
    missing = [f for f in ("heldout_a", "heldout_b", "mask") if getattr(ctx, f) is None]
    if missing:
        raise ValueError(
            f"{name} needs MetricContext {missing}: declare data.emit_heldout_repetitions: true."
        )
    if ctx.acquirable is None:
        raise ValueError(
            f"{name} needs MetricContext.acquirable, the pass's acquirable-bin plane; the "
            "strategy that holds the per-coil target supplies it."
        )
    pred = _as_complex_image(prediction)
    for field in ("heldout_a", "heldout_b"):
        ref = getattr(ctx, field)
        if ref is not None and _as_complex_image(ref).shape != pred.shape:
            raise ValueError(
                f"{name}: {field} {tuple(_as_complex_image(ref).shape)} does not match the "
                f"prediction {tuple(pred.shape)}."
            )
    return _shared_statistics(ctx, prediction)


class _HeldoutRingMetric:
    """One ring and split of the held-out-repetition judge (per-coil k-space, no target)."""

    kind: str = ""
    ring: int = 0
    split: int = 0
    metric_name: str = ""

    @property
    def name(self) -> str:
        return self.metric_name

    @property
    def higher_is_better(self) -> bool:
        return KINDS[self.kind][1]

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
        # A context-free (image) pass has no per-coil k-space; the k-space seam owns the value.
        if not ctx.has("pred_kspace"):
            return NAN
        sums = _checked(self.metric_name, self.kind, prediction, ctx)
        return judge_value(sums, self.kind, self.split, self.ring)


def _register(
    kind: str, ring_name: str, ring: int, split_name: str, split: int
) -> type[_HeldoutRingMetric]:
    stem, higher, _ = KINDS[kind]
    name = f"{stem}_{ring_name}_{split_name}"
    attrs = {"kind": kind, "ring": ring, "split": split, "metric_name": name}
    cls = type(f"HeldoutRing_{kind}_{ring_name}_{split_name}", (_HeldoutRingMetric,), attrs)
    cls.__doc__ = _HeldoutRingMetric.__doc__
    needs = ("pred_kspace", "mask", "heldout_a", "heldout_b")
    register_metric(
        name, requires_reference=False, needs=needs, direction="higher" if higher else "lower"
    )(cls)
    return cls


#: ``{name: class}`` for every kind x ring x split; the diffusion k-space seam routes them.
HELDOUT_RING_METRICS: dict[str, type[_HeldoutRingMetric]] = {
    f"{KINDS[kind][0]}_{ring_name}_{split_name}": _register(
        kind, ring_name, ring, split_name, split
    )
    for kind in KINDS
    for ring_name, ring in RINGS
    for split_name, split in SPLITS
}

#: ``{name: whether its pooled value is |ratio - 1|}``, what ``pooled_ratio`` finalises.
POOLED_DEVIATION: dict[str, bool] = {
    name: KINDS[cls.kind][2] for name, cls in HELDOUT_RING_METRICS.items()
}


def judge_sum_columns(
    names: tuple[str, ...] | list[str], prediction: Tensor, context: MetricContext
) -> dict[str, Tensor]:
    """``<name>_num`` / ``<name>_den`` per scored slice for the judge names in ``names``.

    Divided by the slice count so the pass's sample-weighted mean is the pooled sum over
    slices (up to one constant shared by numerator and denominator), plus :data:`SLICES_KEY`.
    """
    out: dict[str, Tensor] = {}
    slices = prediction.shape[0]
    if any(name in HELDOUT_RING_METRICS for name in names):
        out[SLICES_KEY] = torch.full((), float(slices), device=prediction.device)
    for name in names:
        cls = HELDOUT_RING_METRICS.get(name)
        if cls is None:
            continue
        sums = _checked(name, cls.kind, prediction, context)
        num, den = judge_parts(sums, cls.kind, cls.split, cls.ring)
        out[f"{name}_num"], out[f"{name}_den"] = num / slices, den / slices
    return out


__all__ = [
    "HELDOUT_RING_METRICS",
    "KINDS",
    "POOLED_DEVIATION",
    "SLICES_KEY",
    "judge_statistics",
    "judge_sum_columns",
    "judge_value",
    "ratio_value",
]
