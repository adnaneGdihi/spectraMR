"""Declarations of the OOD-gate fit operation (U2, U4); ``OODGatePredictConfig`` is mounted at ``certification.ood_gate``.

Do not add ``from __future__ import annotations``: the dataclass and models are read at runtime.
"""

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Verdict = Literal["accept", "reject", "unseen_group"]
Action = Literal["model", "flagged", "abstained", "classical_sense"]


@dataclass(frozen=True)
class GateDecision:
    """One volume's gate outcome; a row of ``ood_gate_decisions.json``."""

    case_id: str
    score: float
    group: str | None
    p_value: float
    alpha: float
    n_group: int
    verdict: Verdict
    action: Action


class OODGroupingConfig(BaseModel):
    """Mondrian grouping: half-open field-strength bins in tesla (U4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    by: Literal["field_strength"]
    bins: dict[str, tuple[float, float]]
    min_group_size: int | None = Field(default=None, ge=1)  # None = ceil(1/alpha) - 1
    small_group: Literal["raise", "pool"] = "raise"
    unseen_group: Literal["reject", "raise"] = "reject"

    @model_validator(mode="after")
    def _bins_are_half_open_and_disjoint(self) -> "OODGroupingConfig":
        if not self.bins:
            raise ValueError("groups.bins must name at least one bin when groups.by is set.")
        ordered = sorted(self.bins.items(), key=lambda kv: kv[1])
        for name, (lo, hi) in ordered:
            if not lo < hi:
                raise ValueError(f"bin {name!r}: need lo < hi, got [{lo}, {hi}).")
        for (a, (_, a_hi)), (b, (b_lo, _)) in pairwise(ordered):
            if b_lo < a_hi:
                raise ValueError(
                    f"bins {a!r} and {b!r} overlap: half-open [lo, hi) must be disjoint."
                )
        return self


OnReject = Literal["flag_only", "abstain"]


class OODGatePredictConfig(BaseModel):
    """``certification.ood_gate``: what predict does with a gate; declaring it turns the gate on (U9)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    on_reject: OnReject
    require_gate: bool = False  # True: a checkpoint without a gate refuses instead of running ungated


class FitOODGateConfig(BaseModel):
    """The ``fit_ood_gate:`` block of a checkpoint-operation YAML."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(default=0.1, gt=0.0, lt=1.0)
    score: str = "ndcr"  # must be a calibration score that needs no reference (checked at fit)
    aggregation: Literal["pooled", "max"] = "pooled"
    groups: OODGroupingConfig | None = None  # None = marginal

    @property
    def size_floor(self) -> int:
        """Smallest group that can ever reject: ``ceil(1/alpha) - 1``."""
        return math.ceil(1.0 / self.alpha) - 1


class GroupReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bin: tuple[float, float] | None
    n: int
    pooled: bool


class FitOODGateReport(BaseModel):
    """Written by the runner as ``operation_report.json``; exchangeability stamps included."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float
    score: str
    aggregation: Literal["pooled", "max"]
    tie_rule: Literal["ge"] = "ge"
    num_volumes: int
    groups: dict[str, GroupReport]
    unseen_group: Literal["reject", "raise"]
    min_group_size: int
    table_sha256: str
    degenerate_fraction: float
    weights_sha256: str
    input_sampling: Literal["retrospective", "acquired"]
    transform_signature: str
    calibration_manifest_sha256: str
    split_check: dict[str, Any]  # {status, key_kind}
    num_subjects: int
    unit: str = "one volume per subject (first by sorted file_id)"
    acceleration: float
    mask_family: str
