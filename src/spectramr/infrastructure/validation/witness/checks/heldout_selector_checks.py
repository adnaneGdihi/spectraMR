"""``heldout_selector.rings_open``: the judge selector can select on this arm's masks.

``heldout_slope_dev_unmeasured`` is NaN when any of mid1, mid2 and high has no unmeasured
bin, and early stopping ignores a NaN pass. A mask family that closes a ring at a scored
validation rung therefore makes every pass NaN and writes no best checkpoint; the run
finishes looking healthy after patience x interval of GPU time. The masks are fixed by the
config, so this is decided before launch: build the cascade the arm builds, take the mask
validation reverse-samples at each scored rung, and count the unmeasured acquirable bins per
ring.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.cascade_levels import CASCADING_LEVELS
from spectramr.core.metrics.heldout_selector import SELECTOR_NAME
from spectramr.core.metrics.ring_power import RINGS, _edges, _radius
from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
    _matrix,
    _not_applicable,
    build_process_from_config,
    phase_encode_axis_of,
    subject_settings,
)
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["closed_rings", "heldout_selector_rings_open", "selects_on_the_judge"]

_NAME = "heldout_selector.rings_open"
_CATEGORY = "metrics_misconfiguration"
_KEYS = ("early_stopping.metric", "metrics.best_metric_name", "undersampling.acceleration_type")


def selects_on_the_judge(doc: dict) -> bool:
    """Whether the arm's checkpoint selector is ``heldout_slope_dev_unmeasured``."""
    early = (doc.get("early_stopping") or {}).get("metric")
    best = (doc.get("metrics") or {}).get("best_metric_name")
    return any(SELECTOR_NAME in str(name) for name in (early, best) if name)


def _scored_rungs(doc: dict) -> list[float]:
    from spectramr.core.cascading_validation import normalize_cascade_levels

    levels = ((doc.get("validation") or {}).get("cascade") or {}).get("levels")
    return [float(r) for r in (normalize_cascade_levels(levels) if levels else CASCADING_LEVELS)]


def _acquirable(doc: dict, shape: tuple[int, int]) -> torch.Tensor:
    """``[H, W]`` acquirable bins: the declared acquired PE lines, centred, else every bin."""
    out = torch.ones(shape, dtype=torch.bool)
    acquisition = (doc.get("data") or {}).get("acquisition") or {}
    lines: Any = acquisition.get("acquired_pe_lines")
    if isinstance(lines, dict):
        lines = min(lines.values()) if lines else None
    axis = phase_encode_axis_of(doc)
    if not lines or axis is None:
        return out
    extent = shape[axis]
    keep = torch.zeros(extent, dtype=torch.bool)
    start = max(0, (extent - int(lines)) // 2)
    keep[start : start + int(lines)] = True
    return out & (keep[None, :] if axis in (-1, 1) else keep[:, None])


def closed_rings(doc: dict, settings: Any | None = None) -> dict[float, list[str]] | None:
    """``{rung: rings with no unmeasured acquirable bin}``; None when no cascade is built."""
    from spectramr.models.diffusion.cold_rung import RungStatus, rung_for_acceleration

    process = build_process_from_config(doc, settings)
    if process is None:
        return None
    shape = _matrix(doc)
    accelerator = process.mask_generator._get_accelerator(None)
    cpu = torch.device("cpu")
    ring = (torch.bucketize(_radius(*shape, cpu), _edges(cpu), right=True) - 1).view(shape)
    acquirable = _acquirable(doc, shape)
    out: dict[float, list[str]] = {}
    for rung in _scored_rungs(doc):
        resolved = rung_for_acceleration(accelerator, rung, process.num_timesteps)
        if resolved.status is not RungStatus.OK:
            continue  # validation skips the rung; the ladder witnesses own that defect
        # An off-grid process's mask_at is its grid coverage, so "measured" reads as covered.
        kept = process.mask_at(int(resolved.timestep), shape).to(cpu).bool().view(shape)
        open_bins = acquirable & ~kept
        closed = [name for name, j in RINGS if not bool((open_bins & (ring == j)).any())]
        if closed:
            out[rung] = closed
    return out


def _verdict(passed: bool, message: str, severity: Severity) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=_NAME,
        passed=passed,
        message=message,
        severity=severity,
        category=_CATEGORY,
        stage=Stage.CONSTRUCT,
        tier=Tier.T1,
        yaml_keys=_KEYS,
    )


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.CONSTRUCT,
    tiers=(Tier.T1,),
    subjects=(Subject.CONFIG,),
    severity=Severity.ERROR,
    description="The judge selector has an unmeasured bin in every ring at every scored rung",
    fix_hint=(
        "Select on another metric, or use a mask family (density_nested) that leaves "
        "unmeasured bins in mid1, mid2 and high at every validation.cascade.levels rung."
    ),
)
def heldout_selector_rings_open(subject: WitnessSubject) -> WitnessVerdict:
    """Refuse a judge selector whose masks close a ring at a scored rung."""
    doc = subject.raw_config or {}
    if not selects_on_the_judge(doc):
        return _not_applicable(_NAME, Tier.T1)
    closed = closed_rings(doc, subject_settings(subject))
    if closed is None:
        return _not_applicable(_NAME, Tier.T1)
    if not closed:
        return _verdict(
            True, "every ring keeps unmeasured bins at every scored rung", Severity.INFO
        )
    where = "; ".join(f"R={r:g}: {', '.join(rings)}" for r, rings in sorted(closed.items()))
    return _verdict(
        False,
        f"{SELECTOR_NAME} is NaN on every pass, so early stopping never selects: the masks "
        f"leave no unmeasured bin in {where}.",
        Severity.ERROR,
    )
