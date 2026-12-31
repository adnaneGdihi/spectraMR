r"""Per-ring gain of the reconstruction on the input's own noise, over the measured bins.

Two registered, phase-aligned repetitions :math:`y_1, y_2` of one slice share the object and
differ only by noise, so :math:`y_1-y_2` is pure noise. Feeding both through the same model at
the same rung and mask, with :math:`\langle u,v\rangle_j=\operatorname{Re}\sum_{k\in j}\bar u_k
v_k` over the measured acquirable bins of ring :math:`j` (coil-summed, slice-summed),

.. math::

    g_j = \frac{\langle f(y_1)-f(y_2),\; y_1-y_2\rangle_j}{\langle y_1-y_2,\; y_1-y_2\rangle_j}.

On the validation path :math:`f` is the network's **pre-DC** proposal at the rung (the
diffusion seam supplies it), so the value is what the network learned, not what data
consistency writes back. A linear :math:`f(y)=a\,y` reads :math:`a`; the zero-filled baseline
reads 1; the squared-error optimum under a target that averages the input at weight :math:`1/K`
reads :math:`1/K` (``CAMPAIGN_REVIEW.md`` P2.4); a proposal that ignores the input's noise
reads 0. Two-sided: the registered direction ("higher") is nominal, report it and never
select on it.

``ring_input_noise_gain_<ring>_measured`` for the rings ``mid1``, ``mid2``, ``high`` and
``outer`` of :func:`~spectramr.core.metrics.ring_power.ring_partition`. The bins are the rung
mask's measured bins that ``heldout_a`` acquired (``acquirable_bins``). :math:`y_1` is the
measurement (``MetricContext.y_kspace``), :math:`y_2` is ``heldout_a``, :math:`f(y_1)` is the
scored prediction (``pred_kspace``) and :math:`f(y_2)` is ``pred_alt``. A pass value is a ratio of sums (``pooled_ratio``); a ring with no noise power
(:math:`y_1=y_2`, or no measured bin) reads NaN.
"""

from __future__ import annotations

import torch
from torch import Tensor

from spectramr.core.metrics.acquired_bin_error import _measured, acquirable_bins
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.heldout_ring_judge import SLICES_KEY, ratio_value
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.ring_power import RING_PARTITION, ring_partition

NAN = float("nan")
#: ``(ring name, ring_partition index)``; the centre ring is left out.
GAIN_RINGS: tuple[tuple[str, int], ...] = tuple(
    (name, index) for index, name in enumerate(RING_PARTITION) if name != "centre"
)
STEM = "ring_input_noise_gain"
#: What the metric reads off the context, besides the prediction.
NEEDS: tuple[str, ...] = ("pred_kspace", "y_kspace", "mask", "heldout_a", "pred_alt")


def gain_ring_sums(planes: list[Tensor], bins: Tensor) -> Tensor:
    """``[len(planes), len(GAIN_RINGS)]`` batch sums of ``[B, H, W]`` planes over boolean ``bins``."""
    batch, height, width = planes[0].shape
    weights = bins.reshape(batch, -1).to(torch.float32)
    features = torch.stack([p.reshape(batch, -1) for p in planes], dim=1) * weights[:, None, :]
    # Centre to the dump column, the rest to GAIN_RINGS order; one GEMM against membership.
    slot = (ring_partition(height, width, bins.device) - 1) % len(RING_PARTITION)
    membership = torch.nn.functional.one_hot(slot, len(RING_PARTITION)).to(features.dtype)
    return torch.matmul(features, membership)[:, :, : len(GAIN_RINGS)].sum(dim=0)


def gain_statistics(
    prediction: Tensor, pred_alt: Tensor, y1: Tensor, y2: Tensor, mask: Tensor
) -> Tensor:
    """``[2, len(GAIN_RINGS)]`` batch sums of :math:`\\langle\\Delta f,\\Delta y\\rangle` and
    :math:`\\|\\Delta y\\|^2` per ring over the measured acquirable bins."""
    f1, f2 = _as_complex_image(prediction), _as_complex_image(pred_alt)
    a, b = _as_complex_image(y1), _as_complex_image(y2)
    if not (f1.shape == f2.shape == a.shape == b.shape):
        raise ValueError(
            f"{STEM}: prediction {tuple(f1.shape)}, pred_alt {tuple(f2.shape)}, y_kspace "
            f"{tuple(a.shape)} and heldout_a {tuple(b.shape)} must share one layout."
        )
    dy, df = a - b, f1 - f2
    planes = [
        (df.conj() * dy).real.sum(dim=1),
        (dy.real.square() + dy.imag.square()).sum(dim=1),
    ]
    return gain_ring_sums(planes, acquirable_bins(b) & _measured(mask, b))


def _statistics(name: str, prediction: Tensor, ctx: MetricContext) -> Tensor:
    missing = [f for f in NEEDS[1:] if getattr(ctx, f) is None]
    if missing:
        raise ValueError(
            f"{name} needs MetricContext {missing}: declare data.emit_heldout_repetitions: true "
            "on a kspace_cold_diffusion arm, whose validation runs the model on heldout_a."
        )
    return gain_statistics(prediction, ctx.pred_alt, ctx.y_kspace, ctx.heldout_a, ctx.mask)


class _InputNoiseGain:
    """One ring's input-noise gain on the measured bins (two-sided; report only)."""

    ring: int = 0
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
        del target
        ctx = resolve_context(context, kwargs)
        # A context-free (image) pass has no per-coil k-space; the k-space seam owns the value.
        if not ctx.has("pred_kspace"):
            return NAN
        num, den = _statistics(self.metric_name, prediction, ctx)[:, self.ring]
        return ratio_value(num, den, False)


def _register(ring_name: str, ring: int) -> type[_InputNoiseGain]:
    name = f"{STEM}_{ring_name}_measured"
    attrs = {"ring": ring, "metric_name": name, "__doc__": _InputNoiseGain.__doc__}
    cls = type(f"InputNoiseGain_{ring_name}", (_InputNoiseGain,), attrs)
    register_metric(name, requires_reference=False, needs=NEEDS, direction="higher")(cls)
    return cls


#: ``{name: class}``; the diffusion k-space seam routes them and runs the second forward.
INPUT_NOISE_GAIN_METRICS: dict[str, type[_InputNoiseGain]] = {
    f"{STEM}_{ring_name}_measured": _register(ring_name, column)
    for column, (ring_name, _) in enumerate(GAIN_RINGS)
}

#: ``{name: False}``: pooled as a plain ratio of sums (``pooled_ratio``).
POOLED_GAIN: dict[str, bool] = dict.fromkeys(INPUT_NOISE_GAIN_METRICS, False)


def gain_sum_columns(
    names: tuple[str, ...] | list[str], prediction: Tensor, context: MetricContext
) -> dict[str, Tensor]:
    """``<name>_num`` / ``<name>_den`` per scored slice for the gain names in ``names``.

    The same convention as ``judge_sum_columns``, with the same :data:`SLICES_KEY` column.
    """
    wanted = [n for n in names if n in INPUT_NOISE_GAIN_METRICS]
    if not wanted:
        return {}
    slices = prediction.shape[0]
    sums = _statistics(wanted[0], prediction, context) / slices
    out = {SLICES_KEY: torch.full((), float(slices), device=prediction.device)}
    for name in wanted:
        num, den = sums[:, INPUT_NOISE_GAIN_METRICS[name].ring]
        out[f"{name}_num"], out[f"{name}_den"] = num, den
    return out


__all__ = [
    "GAIN_RINGS",
    "INPUT_NOISE_GAIN_METRICS",
    "POOLED_GAIN",
    "gain_ring_sums",
    "gain_statistics",
    "gain_sum_columns",
]
