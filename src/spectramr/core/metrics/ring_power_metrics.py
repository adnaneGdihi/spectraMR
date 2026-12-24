"""The registered ``ring_*`` metrics over :mod:`spectramr.core.metrics.ring_power`'s statistics.

Split from that module: it owns the ring geometry and the statistics; this one
owns the shared pass, the metric classes and their registration.
"""

from __future__ import annotations

import torch
from torch import Tensor

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.ring_power import NAN, RINGS, SPLITS, ring_statistics


def _shared_statistics(
    prediction: Tensor, target: Tensor, mask: Tensor | None = None
) -> dict[str, Tensor]:
    """``ring_statistics`` with the noise floor, taken once for all fifteen ring metrics."""
    return memo(
        "ring_statistics",
        lambda: ring_statistics(prediction, target, with_noise=True, mask=mask),
        prediction,
        target,
        mask,
    )


def _ring_value(stats: dict[str, Tensor], kind: str, index: int) -> Tensor:
    """One ring's 0-d device value for ``kind``; NaN when the ring holds no acquired energy."""
    err, tgt, pred = stats["error"][index], stats["target"][index], stats["prediction"][index]
    count = stats["count"][index]
    defined = (count > 0) & (tgt > 0)
    safe_tgt = torch.where(defined, tgt, torch.ones_like(tgt))
    if kind == "power_ratio":
        value = pred / safe_tgt
    elif kind == "nrmse":
        value = (err / safe_tgt).sqrt()
    else:
        sigma2 = stats["sigma2"]
        has_floor = sigma2 > 0
        snr = (safe_tgt / (count.clamp_min(1) * stats["coils"])) / torch.where(
            has_floor, sigma2, torch.ones_like(sigma2)
        )
        value = torch.where(has_floor, snr, NAN)
    return torch.where(defined, value, NAN)


class _RingMetric:
    """One ring's statistic of the per-coil k-space prediction against the target (full-reference)."""

    ring: int = 0
    kind: str = ""
    metric_name: str = ""

    @property
    def name(self) -> str:
        return self.metric_name

    @property
    def higher_is_better(self) -> bool:
        return self.kind != "nrmse"

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float | Tensor:
        # The prediction is per-coil k-space, which only the strategy that produced it
        # knows is k-space; ``pred_kspace`` declares that domain, so a context-free image
        # pass returns NaN and the seam owns the value.
        ctx = resolve_context(context, kwargs)
        if target is None or not ctx.has("pred_kspace"):
            return NAN
        if _as_complex_image(prediction).shape != _as_complex_image(target).shape:
            return NAN
        # The mask only keys the shared pass, so the split metrics on the same pair reuse it.
        stats = _shared_statistics(prediction, target, ctx.mask if ctx.has("mask") else None)
        return _ring_value(stats, self.kind, self.ring)


class _SplitRingPowerRatio:
    """One ring's power ratio over the measured or the unmeasured acquirable bins (higher is better)."""

    ring: int = 0
    split: int = 0
    metric_name: str = ""

    @property
    def name(self) -> str:
        return self.metric_name

    higher_is_better = True

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float | Tensor:
        ctx = resolve_context(context, kwargs)
        # No k-space declaration or no mask, no split: the validation seam supplies both.
        if target is None or not ctx.has("pred_kspace") or not ctx.has("mask") or ctx.mask is None:
            return NAN
        if _as_complex_image(prediction).shape != _as_complex_image(target).shape:
            return NAN
        split_sums = _shared_statistics(prediction, target, ctx.mask)["split"][self.split]
        tgt, pred, count = split_sums[1:, self.ring]
        defined = (count > 0) & (tgt > 0)
        # A 0-dim device tensor: the computer defers it into its single fused host transfer.
        return torch.where(defined, pred / torch.where(defined, tgt, torch.ones_like(tgt)), NAN)


def _register(kind: str, ring_name: str, index: int) -> type:
    name = f"ring_{kind}_{ring_name}"
    cls = type(
        f"RingMetric_{kind}_{ring_name}",
        (_RingMetric,),
        {"ring": index, "kind": kind, "metric_name": name, "__doc__": _RingMetric.__doc__},
    )
    direction = "lower" if kind == "nrmse" else "higher"
    register_metric(name, requires_reference=True, needs=("pred_kspace",), direction=direction)(cls)
    return cls


def _register_split(ring_name: str, index: int, split_name: str, split: int) -> type:
    name = f"ring_power_ratio_{ring_name}_{split_name}"
    cls = type(
        f"RingPowerRatio_{ring_name}_{split_name}",
        (_SplitRingPowerRatio,),
        {
            "ring": index,
            "split": split,
            "metric_name": name,
            "__doc__": _SplitRingPowerRatio.__doc__,
        },
    )
    register_metric(
        name, requires_reference=True, needs=("pred_kspace", "mask"), direction="higher"
    )(cls)
    return cls


#: ``{"ring_<kind>_<ring>": class}``; kinds are ``power_ratio``, ``nrmse`` and ``target_snr``,
#: plus ``ring_power_ratio_<ring>_{measured,unmeasured}``. The diffusion strategy routes every
#: name here through its per-coil k-space pass with the rung mask.
RING_METRICS: dict[str, type] = {
    **{
        f"ring_{kind}_{ring_name}": _register(kind, ring_name, index)
        for kind in ("power_ratio", "nrmse", "target_snr")
        for ring_name, index in RINGS
    },
    **{
        f"ring_power_ratio_{ring_name}_{split_name}": _register_split(
            ring_name, index, split_name, split
        )
        for ring_name, index in RINGS
        for split_name, split in SPLITS
    },
}


__all__ = ["RING_METRICS"]
