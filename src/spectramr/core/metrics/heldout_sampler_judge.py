r"""Judge of a stochastic k-space sampler on the unmeasured bins, against unread repetitions.

Per ring ``<r>`` in mid1, mid2, high (sums: ``heldout_sampler_sums``; :math:`k_i` the members,
:math:`\mu` their mean, :math:`y_a,y_b` two unread repetitions, cross
:math:`=\langle y_a,y_b\rangle-\langle\mu,y_a\rangle-\langle\mu,y_b\rangle+P(\mu)`, an unbiased
estimate of :math:`\|x-\mu\|^2`; ``rep_cross_error`` is not, outside a two-repetition reference):

``ring_sample_power_over_signal_<r>``
    :math:`\sum_i P(k_i)/N` over :math:`\langle y_a,y_b\rangle` (I1) on every unmeasured
    acquirable bin; beside ``ring_power_over_signal_<r>_unmeasured`` of the mean. Two-sided.
``ring_spread_ratio_<r>``
    :math:`\sum_i P(k_i-\mu)/N` over cross (I2) on the free bins; 1 for an exact sample.
``ring_residual_open_fraction_<r>``
    free bins over unmeasured acquirable bins: how much of the ring the gate opened.
``ring_spread_log_dev_<r>``
    :math:`|\log` spread ratio :math:`|`, lower is better; the band [0.8, 1.25] is
    :math:`\le\log 1.25`. A sampler with no residual reads ``inf``.
``ring_coherence_gap_<r>``
    :math:`H(k)-H(\mu)^2` (I3), :math:`H(z)=\langle z,y_a\rangle/\sqrt{P(z)\langle y_a,y_b\rangle}`,
    on the free bins: 0 for an exact sample, negative for over-dispersed texture. NaN where
    :math:`|b(\mu)-1|>0.05`, :math:`b(\mu)=\langle\mu,y_a\rangle/P(\mu)`: the identity needs a
    calibrated mean. Two-sided. Reported, not for selection: for a calibrated mean plus an
    independent residual it is 0 exactly when the spread ratio is 1, so it adds nothing to the
    spread there; it is a diagnostic of residuals that are not independent of the mean.
``ring_heldout_energy_score_<r>``
    fair energy score of the members **plus fresh measurement noise** against :math:`y_a`,
    per slice, on every unmeasured acquirable bin; lower is better. Without the noise the score
    is proper for :math:`y_a=x+n`, not for :math:`x`, and rewards fabricated texture. Reported,
    not for selection: at validation sizes it barely separates samplers inside the band.
``heldout_sampler_spread_dev_unmeasured``
    the sampler selector: mean over the open rings of the pooled ``ring_spread_log_dev``, lower
    is better; NaN if any open ring's :math:`|b(\mu)-1|>0.05` on its free bins, because an
    uncalibrated mean voids sampler selection, or if every ring is closed. A ring is closed when
    the data gate (SNR gate, unmeasured, acquirable, inside the gap cells) opened none of its
    bins on any slice of the pass, read off ``residual_gate`` and never off kappa. A ring the
    data opened but calibration emptied (kappa 0 on every cell) has no free bin and voids the
    selector: closing it would let a model's own calibration drop its worst ring.
``heldout_sampler_rings_closed``
    how many rings the data gate closed for the whole pass (report only).

The free-bin sums pool only the slices whose gate opened the ring. A pass value is a function
of pass-pooled sums (``pooled_ratio``), never a mean of per-batch values. The metrics read
``members``, ``mu``, ``residual_free`` and (energy) ``member_noise_factor`` and ``generator``
from the context and raise without them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from torch import Tensor

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.heldout_ring_judge import NAN, SLICES_KEY
from spectramr.core.metrics.heldout_sampler_judge_kinds import (
    COMPOSITE_NAME,
    KINDS,
    RINGS_CLOSED_NAME,
    Parts,
)
from spectramr.core.metrics.heldout_sampler_sums import (
    add_measurement_noise,
    as_member_stack,
    sampler_statistics,
)
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.ring_power import RINGS

_SINGLE = ("selector", "rings_closed")
_PARTS: dict[str, tuple[str, ...]] = dict.fromkeys(KINDS, ("num", "den"))
_PARTS["coherence"] = ("ka", "kk", "ab", "ma", "mm")
_PARTS["selector"] = tuple(f"{p}_{r}" for r, _ in RINGS for p in ("dd", "cx", "ma", "mm", "gn"))
_PARTS["rings_closed"] = tuple(f"gn_{r}" for r, _ in RINGS)


def _statistics(name: str, kind: str, ctx: MetricContext) -> Tensor:
    """The pass's shared sums, drawn once per tensor set so every ring sees one noise draw."""
    fields = ["members", "mu", "residual_free", "residual_gate", "heldout_a", "heldout_b", "mask"]
    if kind == "energy":
        fields += ["member_noise_factor", "generator"]
    missing = [f for f in fields if getattr(ctx, f) is None]
    if missing:
        raise ValueError(
            f"{name} needs MetricContext {missing}: a residual sampler (validation.sampling."
            "residual) supplies members, mu, residual_free and residual_gate; "
            "data.emit_heldout_repetitions "
            "the repetitions; the energy score a noise factor and a seeded generator."
        )
    required: list[Tensor] = [getattr(ctx, f) for f in fields[:7]]
    tensors = (*required, ctx.heldout_b_present, ctx.member_noise_factor)
    if any(t is not None and t.is_inference() for t in tensors):
        # Such a tensor has no version, so nothing is held and each ring would redraw its noise.
        raise RuntimeError(f"{name}: inference tensors do not track the version its sums key on.")
    # Without grad: a recording pass holds nothing either.
    with torch.no_grad():
        return memo(
            "sampler_statistics",
            lambda: _draw_statistics(ctx, *required),
            *tensors,
            ctx.generator,
        )


def _draw_statistics(
    ctx: MetricContext,
    members: Tensor,
    mu: Tensor,
    free: Tensor,
    gate: Tensor,
    a: Tensor,
    b: Tensor,
    mask: Tensor,
) -> Tensor:
    # Complex [N, B, C, H, W] before the noise: an interleaved stack would drop the factor's phase.
    members = as_member_stack(members, _as_complex_image(a))
    noisy = None
    if ctx.member_noise_factor is not None and ctx.generator is not None:
        noisy = add_measurement_noise(members, ctx.member_noise_factor, ctx.generator)
    return sampler_statistics(
        members,
        mu,
        a,
        b,
        mask,
        free,
        gate=gate,
        present=ctx.heldout_b_present,
        energy_members=noisy,
    )


def _value(name: str, kind: str, ring: int, ctx: MetricContext) -> Tensor:
    _, _, parts, finalise = KINDS[kind]
    return finalise(parts(_statistics(name, kind, ctx), ring))


class _SamplerMetric:
    """One kind and ring of the sampler judge (per-coil k-space, no target)."""

    kind: str = ""
    ring: int = 0
    metric_name: str = ""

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
        del prediction, target
        ctx = resolve_context(context, kwargs)
        # A context-free (image) pass has no per-coil k-space; the k-space seam owns the value.
        if not ctx.has("pred_kspace"):
            return NAN
        return _value(self.metric_name, self.kind, self.ring, ctx)


_NEEDS = (
    "pred_kspace", "mask", "heldout_a", "heldout_b", "members", "mu", "residual_free",
    "residual_gate",
)  # fmt: skip


def _register(name: str, kind: str, ring: int) -> type[_SamplerMetric]:
    attrs = {"kind": kind, "ring": ring, "metric_name": name}
    cls = type(f"HeldoutSampler_{name}", (_SamplerMetric,), attrs)
    cls.__doc__ = _SamplerMetric.__doc__
    needs = _NEEDS + (("member_noise_factor", "generator") if kind == "energy" else ())
    register_metric(name, requires_reference=False, needs=needs, direction=KINDS[kind][1])(cls)
    return cls


#: ``{name: class}`` for every kind x ring, plus the selector.
SAMPLER_JUDGE_METRICS: dict[str, type[_SamplerMetric]] = {
    f"{stem}_{ring_name}": _register(f"{stem}_{ring_name}", kind, ring)
    for kind, (stem, *_) in KINDS.items()
    if kind not in _SINGLE
    for ring_name, ring in RINGS
}
SAMPLER_JUDGE_METRICS[COMPOSITE_NAME] = _register(COMPOSITE_NAME, "selector", 0)
SAMPLER_JUDGE_METRICS[RINGS_CLOSED_NAME] = _register(RINGS_CLOSED_NAME, "rings_closed", 0)


def _float_rule(finalise: Callable[[Parts], Tensor]) -> Callable[[Mapping[str, float]], float]:
    def rule(values: Mapping[str, float]) -> float:
        parts = {k: torch.tensor(v, dtype=torch.float64) for k, v in values.items()}
        return float(finalise(parts))

    return rule


#: ``{name: (sum-column parts, pass finaliser)}`` for ``pooled_ratio``.
SAMPLER_RULES: dict[str, tuple[tuple[str, ...], Callable[[Mapping[str, float]], float]]] = {
    name: (_PARTS[cls.kind], _float_rule(KINDS[cls.kind][3]))
    for name, cls in SAMPLER_JUDGE_METRICS.items()
}


def sampler_sum_columns(
    names: tuple[str, ...] | list[str], context: MetricContext
) -> dict[str, Tensor]:
    """``<name>_<part>`` per scored slice for the sampler names in ``names``, plus the slices."""
    wanted = dict.fromkeys(n for n in names if n in SAMPLER_RULES)
    if not wanted:
        return {}
    if context.mu is None:
        raise ValueError(f"{sorted(wanted)} need MetricContext mu (a residual sampler).")
    slices = context.mu.shape[0]
    out: dict[str, Tensor] = {SLICES_KEY: torch.full((), float(slices), device=context.mu.device)}
    for name in wanted:
        cls = SAMPLER_JUDGE_METRICS[name]
        parts = KINDS[cls.kind][2](_statistics(name, cls.kind, context), cls.ring)
        out.update({f"{name}_{p}": v / slices for p, v in parts.items()})
    return out


__all__ = [
    "COMPOSITE_NAME",
    "KINDS",
    "RINGS_CLOSED_NAME",
    "SAMPLER_JUDGE_METRICS",
    "SAMPLER_RULES",
    "sampler_sum_columns",
]
