"""``data.scanner_twin.physiology``, ``blood_flow`` and gas: what the body does to a scan."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_heart import (
    REGULAR_RR_MS,
    ScannerTwinRhythmSchema,
)
from spectramr.config.schemas.data.scanner_twin_navigator import (
    ScannerTwinNavigatorSchema,
    check_navigator,
)
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_vessels import ScannerTwinSlabVesselsSchema

__all__ = ["ScannerTwinBloodFlowSchema", "ScannerTwinPhysiologySchema", "check_body", "filling_of"]


class ScannerTwinPhysiologySchema(BaseModel):
    """What moves inside the patient while the input is scanned. The target shows the patient at
    end-expiration and end-diastole, or as the gate sees the heart (``target_phase``). Periods are drawn per scan, amplitudes per patient."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    breathing: bool = Field(True, description="Breathing; breath_s a breath.")
    heartbeat: bool = Field(True, description="The heartbeat; rr_ms a beat.")
    levels: int = Field(
        4,
        ge=2,
        le=16,
        description="Steps each motion is rounded to: at most their square is played.",
    )

    rhythm: ScannerTwinRhythmSchema | None = Field(
        None,
        description="An irregular rhythm, drawn per scan; unset: regular.",
        json_schema_extra=LATE,
    )
    missed_triggers: float = Field(
        0.0,
        ge=0,
        lt=1,
        description="Share of the R waves a gated scan does not see.",
        json_schema_extra=LATE,
    )
    false_triggers: float = Field(
        0.0, ge=0, le=1, description="Share of the beats whose T wave a gated scan takes for an R "
        "wave.", json_schema_extra=LATE)  # fmt: skip

    breath_s: tuple[float, float] = Field(
        (3.5, 5.5),
        description="Range of the length of a breath, drawn per scan.",
        json_schema_extra=LATE,
    )
    rr_ms: tuple[float, float] = Field(
        REGULAR_RR_MS, description="Range of the RR interval, drawn per scan: 60000 over the beats a "
        "minute.", json_schema_extra=LATE)  # fmt: skip
    beat_start: tuple[float, float] = Field(
        (0.0, 1.0),
        description="Range of the share of a beat at which a scan starts, 0 the R wave.",
        json_schema_extra=LATE,
    )

    filling: Literal["one_wave", "early_and_atrial"] | None = Field(
        None,
        description="How the heart fills. one_wave: full from 0.6 of the beat on. early_and_atrial: "
        "the published rates of healthy adults, a quarter contracted until the atrium fills it. Unset: "
        "early_and_atrial in a cine, else one_wave.",
        json_schema_extra=LATE,
    )
    target_phase: Literal["end_diastole", "gate"] = Field(
        "end_diastole",
        description="item: scan: the state of the heart in the target. gate: as a gated scan sees it.",
        json_schema_extra=LATE,
    )

    navigator: ScannerTwinNavigatorSchema | None = Field(
        None,
        description="A gated scan reads after the R waves at which the breath is out, and waits through "
        "the others; unset: after each.",
        json_schema_extra=LATE,
    )

    @model_validator(mode="after")
    def the_heart_is_read(self) -> ScannerTwinPhysiologySchema:
        for name in ("filling", "target_phase"):
            if not self.heartbeat and getattr(self, name) != type(self).model_fields[name].default:
                raise ValueError(f"scanner_twin.physiology.{name} is read with heartbeat: true")
        return self

    @model_validator(mode="after")
    def ranges_are_read(self) -> ScannerTwinPhysiologySchema:
        limits = {"breath_s": (1.0, 20.0), "rr_ms": (300.0, 2000.0), "beat_start": (0.0, 1.0)}
        for name, (least, most) in limits.items():
            low, high = getattr(self, name)
            if not least <= low <= high <= most:
                raise ValueError(
                    f"scanner_twin.physiology.{name} needs {least:g} <= low <= high <= {most:g}, got "
                    f"{(low, high)}"
                )
            motion = "breathing" if name == "breath_s" else "heartbeat"
            if not getattr(self, motion) and (low, high) != type(self).model_fields[name].default:
                raise ValueError(f"scanner_twin.physiology.{name} is read with {motion}: true")
        return self

    @model_validator(mode="after")
    def something_moves(self) -> ScannerTwinPhysiologySchema:
        if not (self.breathing or self.heartbeat):
            raise ValueError("scanner_twin.physiology moves nothing: leave the block out instead")
        return self


class ScannerTwinBloodFlowSchema(BaseModel):
    """Flowing blood, ``spectramr_io.blood_flow.BloodFlow``: one mean velocity for all blood, in
    cm/s. The defaults are assumptions of the order of the flow in the heart and great vessels."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    systolic_cm_s: float = Field(40.0, ge=0, allow_inf_nan=False, description="In systole.")
    diastolic_cm_s: float = Field(10.0, ge=0, allow_inf_nan=False, description="In diastole.")
    profile: Literal["plug", "laminar"] = Field("laminar", description="Over the cross-section.")
    direction: tuple[float, float, float] = Field(
        (0.0, 0.0, 1.0), description="(x, y, z); z is through the slice."
    )
    phase: Literal["diastole", "systole", "mean"] | None = Field(
        None,
        description="The part of the beat whose speed the target shows, and every scan that does not play "
        "the beat; unset: diastole for a heart that beats, else the mean over the beat.",
        json_schema_extra=LATE,
    )
    inflow: bool = Field(True, description="Fresh blood in gradient echoes and balanced scans.")
    velocity_phase: bool = Field(True, description="Phase and dephasing from the gradients.")
    vessels: ScannerTwinSlabVesselsSchema | None = Field(
        None,
        description="item: volume: the vessels of the slab, instead of one velocity for all blood; "
        "unset: those of spectramr_io.",
        json_schema_extra=LATE,
    )

    @model_validator(mode="after")
    def something_flows(self) -> ScannerTwinBloodFlowSchema:
        if not (self.inflow or self.velocity_phase):
            raise ValueError(
                "scanner_twin.blood_flow has no effect on: leave the block out instead"
            )
        if not any(self.direction):
            raise ValueError("scanner_twin.blood_flow.direction must not be zero")
        return self


def filling_of(config: Any) -> str:
    """How the hearts of ``config`` fill."""
    default = "one_wave" if config.cine is None else "early_and_atrial"
    return config.physiology.filling or default


def _check_target_phase(config: Any) -> None:
    """The input and the target of a gated scan show one state of the heart."""
    row, where = config.physiology, "scanner_twin.physiology"
    if row is None or not row.heartbeat:
        return
    names = [n for a, ns in config.protocol_of.items() if ANATOMIES[a].moves[1] for n in ns]
    gated = [n for n in dict.fromkeys(names) if config.protocols[n].ecg_gated]
    if row.target_phase == "end_diastole":
        if config.cine is None and gated and filling_of(config) != "one_wave":
            raise ValueError(
                f"{where}.filling: early_and_atrial leaves the heart partly contracted at the gate of {gated}, "
                "but the target shows end-diastole; set physiology.target_phase: gate"
            )
        return
    if config.item != "scan":
        raise ValueError(f"{where}.target_phase: gate is read by item: scan, not by {config.item}")
    if free := [n for n in dict.fromkeys(names) if n not in gated]:
        raise ValueError(f"{where}.target_phase: gate needs ecg_gated: true, which {free} do not set")
    if row.rhythm or row.missed_triggers or row.false_triggers:
        raise ValueError(
            f"{where}.target_phase: gate needs a regular heart whose gate sees every beat"
        )


def check_body(config: Any) -> None:
    """Refuse a gate, a breath hold, a motion, a flow or a gas field that nothing would read."""
    row = config.physiology
    listed = {p.split("/")[0] for p in config.patients}
    if row is not None:
        able = [any(ANATOMIES[a].moves[part] for a in listed) for part in (0, 1)]
        for name, there in zip(("breathing", "heartbeat"), able, strict=True):
            if getattr(row, name) and not there:
                raise ValueError(
                    f"scanner_twin.physiology.{name}: none of the anatomies {sorted(listed)} has it"
                )
    _check_target_phase(config)
    check_navigator(config)
    for name, protocol in config.protocols.items():
        users = [a for a, names in config.protocol_of.items() if name in names]
        for knob, motion, part in (("breath_hold", "breathing", 0), ("ecg_gated", "heartbeat", 1)):
            moving = row is not None and getattr(row, motion)
            if getattr(protocol, knob) and not (
                moving and all(ANATOMIES[a].moves[part] for a in users)
            ):
                raise ValueError(
                    f"scanner_twin.protocols.{name}.{knob} takes away the {motion} of "
                    f"scanner_twin.physiology, which {users} does not have"
                )
    # A slab of a brain is given vessels, which its anatomy does not draw.
    slice_flows = config.blood_flow is not None and config.volume is None
    if slice_flows and not any(ANATOMIES[a].blood for a in listed):
        raise ValueError(
            f"scanner_twin.blood_flow: none of the anatomies {sorted(listed)} has blood"
        )
    if config.susceptibility_dephasing and not config.susceptibility:
        raise ValueError("scanner_twin.susceptibility_dephasing needs susceptibility: true")
    if config.susceptibility_shim != 2 and not config.susceptibility:
        raise ValueError("scanner_twin.susceptibility_shim needs susceptibility: true")
    for name in ("physiology", "susceptibility", "blood_flow"):
        if getattr(config, name) and config.measured is not None:
            raise ValueError(
                f"scanner_twin.{name} is read for virtual patients, not by the measured classes"
            )
