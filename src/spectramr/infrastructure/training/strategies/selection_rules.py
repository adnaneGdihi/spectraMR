"""Checkpoint-selection rules over the cascade's stamped metrics (``validation.selection``).

A rule turns a zero-fill-normalised error and the guard metrics at each rung in
``guard_accelerations`` into one selectable composite (``_partial`` when the cascade is
incomplete, per #1303), plus ``val_selection_guard_tripped`` and the per-rung
``val_selection_guard_excess_<R>x``, so a reader sees which rung tripped. The rule set is keyed on
``SelectionRule``, the same enum the schema validates against, so an unknown rule name is
refused at config load and cannot reach :func:`apply_selection_rule`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from spectramr.config.schemas.enums import SelectionRule
from spectramr.config.schemas.validation import ValidationSelectionConfigSchema

#: Rings whose target SNR (per-coil power over sigma^2) reaches this are power-guarded.
SNR_GUARD_MIN = 4.0
_RINGS = ("mid1", "mid2", "high")
#: Rings whose zero-fill-normalised NRMSE the ring-fidelity composite averages; all are required.
_SELECTED_RINGS = ("mid1", "mid2")


@dataclass(frozen=True)
class RuleSpec:
    """A rule's required inputs (for the config health check) and its evaluator."""

    required_metrics: tuple[str, ...]
    apply: Callable[[Mapping[str, float], ValidationSelectionConfigSchema, bool], dict[str, float]]


def _excess(value: float | None, limit: float, key: str) -> float:
    if value is None:
        raise ValueError(
            f"the selection guard needs {key!r} in the cascade, but it was not stamped; every "
            "guard_accelerations rung must be validated and fabrication_excess/nse_hall computed"
        )
    if not math.isfinite(value):
        return math.inf  # an unmeasurable guard fails: max(0.0, nan) would pass it as perfect
    return max(0.0, value - limit)


def _ring_excess(metrics: Mapping[str, float], ring: str, tag: str, limit: float) -> float:
    """One ring's power-guard excess: 0 below ``SNR_GUARD_MIN``, ``inf`` when unmeasurable.

    A finite SNR under the threshold leaves the ring unguarded whatever its ratio. A
    non-finite SNR (no target energy, or no noise floor) or a non-finite ratio on a
    guarded ring fails the guard, as ``_excess`` fails any unmeasurable guard.
    """
    snr_key, ratio_key = f"val_ring_target_snr_{ring}_{tag}", f"val_ring_power_ratio_{ring}_{tag}"
    for key in (snr_key, ratio_key):
        if key not in metrics:
            _excess(None, limit, key)
    snr = float(metrics[snr_key])
    if not math.isfinite(snr):
        return math.inf
    if snr < SNR_GUARD_MIN:
        return 0.0
    return _excess(float(metrics[ratio_key]), limit, ratio_key)


def _rung_tag(level: float) -> str:
    return f"{int(level)}x" if float(level).is_integer() else f"{level}x"


def _guard_excess(
    metrics: Mapping[str, float], cfg: ValidationSelectionConfigSchema
) -> tuple[float, dict[str, float]]:
    """Summed guard excess over ``cfg.guard_accelerations``, and each rung's own excess."""
    per_rung: dict[str, float] = {}
    for level in cfg.guard_accelerations:
        tag = _rung_tag(level)
        excess = _excess(metrics.get(f"val_fabrication_excess_{tag}"), cfg.fabrication_max, f"val_fabrication_excess_{tag}")
        excess += _excess(metrics.get(f"val_nse_hall_{tag}"), cfg.nse_hall_max, f"val_nse_hall_{tag}")
        for ring in _RINGS:
            excess += _ring_excess(metrics, ring, tag, cfg.power_ratio_max)
        per_rung[f"val_selection_guard_excess_{tag}"] = excess
    return sum(per_rung.values()), per_rung


def _composite(
    name: str, error: float, metrics: Mapping[str, float], cfg: ValidationSelectionConfigSchema
) -> dict[str, float]:
    excess, per_rung = _guard_excess(metrics, cfg)
    # A failed guard makes the candidate unselectable, even at penalty 0 (0 * inf is NaN).
    composite = error + cfg.penalty * excess if math.isfinite(excess) else math.inf
    return {
        name: composite,
        "val_selection_guard_tripped": 1.0 if excess > 0.0 else 0.0,
        **per_rung,
    }


def _guarded_ring_fidelity(
    metrics: Mapping[str, float], cfg: ValidationSelectionConfigSchema, complete: bool
) -> dict[str, float]:
    suffix = "_mean" if complete else "_mean_partial"
    keys = [f"val_ring_nrmse_{ring}_vs_zf{suffix}" for ring in _SELECTED_RINGS]
    ring_errors = [metrics[key] for key in keys if key in metrics]
    if not ring_errors:
        raise ValueError(
            f"guarded_ring_fidelity needs val_ring_nrmse_mid{{1,2}}_vs_zf{suffix}, "
            "but the cascade stamped neither; add ring_nrmse_mid1/mid2 to validation.scoring.compute"
        )
    composite = _composite(f"val_guarded_ring_fidelity{suffix}", sum(ring_errors) / len(ring_errors), metrics, cfg)
    if len(ring_errors) < len(keys):
        # A ring that went ``_partial`` on this batch would leave the composite scoring the
        # other ring alone; an absent column lowers the pass's monitor coverage instead.
        del composite[f"val_guarded_ring_fidelity{suffix}"]
    return composite


def _guarded_hfen_vs_zf(
    metrics: Mapping[str, float], cfg: ValidationSelectionConfigSchema, complete: bool
) -> dict[str, float]:
    suffix = "_mean" if complete else "_mean_partial"
    key = f"val_hfen_vs_zf{suffix}"
    if key not in metrics:
        raise ValueError(f"guarded_hfen_vs_zf needs {key!r}, but the cascade did not stamp it; add hfen to validation.scoring.compute")
    return _composite(f"val_guarded_hfen_vs_zf{suffix}", metrics[key], metrics, cfg)


#: What ``_guard_excess`` reads at every guarded rung; a rule that guards must require all of it,
#: or the power-ratio guard is skipped for want of its inputs.
_GUARD_METRICS = (
    "ring_power_ratio_mid1",
    "ring_power_ratio_mid2",
    "ring_power_ratio_high",
    "ring_target_snr_mid1",
    "ring_target_snr_mid2",
    "ring_target_snr_high",
    "fabrication_excess",
    "nse_hall",
)
_REQUIRED_RING_METRICS = ("ring_nrmse_mid1", "ring_nrmse_mid2", *_GUARD_METRICS)

#: The registry. Every ``SelectionRule`` member except ``NONE`` must be a key here.
RULES: dict[SelectionRule, RuleSpec] = {
    SelectionRule.GUARDED_RING_FIDELITY: RuleSpec(
        required_metrics=_REQUIRED_RING_METRICS, apply=_guarded_ring_fidelity
    ),
    SelectionRule.GUARDED_HFEN_VS_ZF: RuleSpec(
        required_metrics=("hfen", *_GUARD_METRICS), apply=_guarded_hfen_vs_zf
    ),
}


def required_metrics(rule: str | SelectionRule) -> tuple[str, ...]:
    """Metric names a rule reads; empty for ``none``. An unknown name raises (rule 3)."""
    resolved = SelectionRule(rule)
    if resolved is SelectionRule.NONE:
        return ()
    return RULES[resolved].required_metrics


def apply_selection_rule(
    rule: str | SelectionRule,
    metrics: Mapping[str, float],
    cfg: ValidationSelectionConfigSchema,
    *,
    complete: bool,
) -> dict[str, float]:
    """The rule's emitted metrics, or ``{}`` for ``none``. Unknown names raise ``ValueError``."""
    resolved = SelectionRule(rule)
    if resolved is SelectionRule.NONE:
        return {}
    return RULES[resolved].apply(metrics, cfg, complete)


__all__ = ["RULES", "SNR_GUARD_MIN", "apply_selection_rule", "required_metrics"]
