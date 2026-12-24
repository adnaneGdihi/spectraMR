"""Declarations of the evaluation protocol (SPEC-LIFECYCLE-001 U6, U8, U10, H6-H9). Not mounted on any schema.

Do not add ``from __future__ import annotations``: the models are read at runtime.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.enums import ShiftAxis

#: Replicates a final evaluation needs per group, and baselines an effective-robustness fit needs.
MIN_SEEDS = 3
MIN_BASELINES = 3

#: The S4 hallucination metrics a protocol arm must compute (U8); a constant, not a knob.
HALLUCINATION_METRICS: frozenset[str] = frozenset({"nse_hall", "eta_null"})


class ShiftTuple(BaseModel):
    """One evaluation's position on every shift axis; ``None`` = not stamped (H7).

    Field names are the ``ShiftAxis`` values; the report columns are ``shift_<axis>``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    field: float | None = None  # tesla
    vendor: str | None = None
    acceleration: float | None = None
    mask: str | None = None
    snr: float | None = None
    anatomy: str | None = None
    motion: float | None = None


class EnsembleSpec(BaseModel):
    """A deep ensemble = the seeds of one replicate group (U6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    replicate_group: str
    residency: Literal["auto", "resident", "swap"] = "auto"


class DriftConfig(BaseModel):
    """Drift-monitor window and per-window confidence (U10)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window: int = Field(default=50, ge=20)
    delta: float = Field(default=0.01, gt=0.0, lt=0.5)


class EvaluationProtocolSchema(BaseModel):
    """``campaign.protocol``: what a final, reportable evaluation must carry (H6-H9)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    final: bool = False
    min_seeds: int = Field(default=MIN_SEEDS, ge=MIN_SEEDS)
    shift_axes: list[ShiftAxis] = Field(default_factory=list)
    test_shift: ShiftTuple | None = None  # the shift of the campaign's test manifest (H7)
    id_report: str | None = None  # the in-distribution campaign report JSON ER is measured against (H8)
    classical_baselines: list[str] = Field(default_factory=list)
    effective_robustness_baselines: list[str] = Field(default_factory=list)  # >= 3 once H8 runs
    ensembles: list[EnsembleSpec] = Field(default_factory=list)
    drift: DriftConfig = Field(default_factory=DriftConfig)

    @model_validator(mode="after")
    def _ensemble_names_are_distinct(self) -> "EvaluationProtocolSchema":
        names = [e.name for e in self.ensembles]  # each name is an output directory
        if len(set(names)) != len(names):
            raise ValueError(f"protocol.ensembles names must be distinct; got {names}")
        return self


def validate_protocol_reads(protocol: EvaluationProtocolSchema | None, arms: set[str]) -> None:
    """Refuse fields no code reads yet and declarations that cannot run (rule 8)."""
    if protocol is None:
        return
    if "drift" in protocol.model_fields_set:
        raise ValueError("protocol field ['drift'] is not read by any code yet; remove it")
    if protocol.shift_axes:
        shift = protocol.test_shift
        unset = [a.value for a in protocol.shift_axes if shift is None or getattr(shift, a.value) is None]
        if unset:
            raise ValueError(f"protocol.shift_axes {unset} have no value in protocol.test_shift")
    if protocol.effective_robustness_baselines:
        names = protocol.effective_robustness_baselines
        if len(set(names)) < MIN_BASELINES or protocol.id_report is None or not set(names) <= arms:
            raise ValueError(
                f"effective_robustness_baselines needs >= {MIN_BASELINES} declared arms and protocol.id_report"
            )
