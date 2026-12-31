"""``data.scanner_twin.functional``: the BOLD run of ``item: series``. SIMULATED; every default size is
an ASSUMPTION of ``spectramr_io.functional_series``, not a measurement."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_bold import (
    ScannerTwinBalloonSchema,
    ScannerTwinNoiseSchema,
    ScannerTwinRunMotionSchema,
    ScannerTwinVeinsSchema,
    check_echoes,
    check_published,
)
from spectramr.config.schemas.data.scanner_twin_eeg import ScannerTwinEegSchema, check_eeg
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_paradigm import (
    Positive,
    ScannerTwinBlocksSchema,
    ScannerTwinEventsSchema,
    ScannerTwinRestSchema,
    Size,
    bounds,
)
from spectramr.config.schemas.data.scanner_twin_response import (
    ScannerTwinHrfSchema,
    ScannerTwinScheduleSchema,
)
from spectramr.config.schemas.data.scanner_twin_trajectories import PLANAR

__all__ = [
    "FAMILIES",
    "ScannerTwinFunctionalSchema",
    "bounds",
    "check_functional",
    "volume_s",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_LATE: dict[str, Any] = {"json_schema_extra": LATE}
#: The protocol families a series repeats.
FAMILIES = (*PLANAR, "gradient_echo")


class ScannerTwinNuisanceSchema(BaseModel):
    """What a run holds besides the activation and thermal noise. Unset: off."""

    model_config = _FROZEN

    drift_percent: Size = Field(0.0, description="Change of the receiver gain over the run.")
    drift_hz: Size = Field(0.0, description="Change of the centre frequency over the run.")
    respiration_r2_per_s: Size = Field(0.0, description="Peak to peak R2* over a breath.")
    respiration_b0_hz: Size = Field(0.0, description="Peak to peak uniform field over a breath.")
    cardiac_r2_per_s: Size = Field(0.0, description="Peak to peak R2* over a heartbeat.")
    cardiac_b0_hz: Size = Field(0.0, description="Peak to peak uniform field over a heartbeat.")
    motion: ScannerTwinRunMotionSchema | None = Field(
        None, description="Head motion; unset: still."
    )
    noise: Literal["published"] | ScannerTwinNoiseSchema | None = Field(
        None, description="Physiological noise in proportion to the signal.", **_LATE
    )  # fmt: skip


class ScannerTwinFunctionalSchema(BaseModel):
    """A run of ``volumes`` of ``slices``. ``scanner_twin.corrects`` names what the target lacks."""

    model_config = _FROZEN

    volumes: int = Field(100, ge=8, le=1000, description="Volumes: the channels of the item.")
    slices: int = Field(
        1, ge=1, le=64,
        description="Contiguous slices. 1: items [volumes, H, W]. More: [volumes, x, y, slices].",
    )  # fmt: skip
    slice_mm: float = Field(5.0, gt=0, description="Slice thickness.")
    slice_order: Literal["interleaved", "sequential"] = Field(
        "interleaved", description="Order the slices of a volume are excited in."
    )
    paradigm: (
        ScannerTwinBlocksSchema | ScannerTwinEventsSchema | ScannerTwinRestSchema
        | ScannerTwinScheduleSchema
    ) = Field(
        default_factory=ScannerTwinBlocksSchema, discriminator="kind",
        description="What the brain does.",
    )  # fmt: skip
    hrf: Literal["published"] | ScannerTwinHrfSchema | None = Field(
        None, description="Shape of the response to a task.", json_schema_extra=LATE
    )
    regions: int | None = Field(
        None, ge=1, le=16, description="Active regions of a task; unset: 3. rest sets its own."
    )
    radius_mm: Positive = Field(10.0, description="Radius of a region.")
    amplitude_per_s: Positive | Literal["published"] = Field(
        0.8,
        description="Fall of R2* in 1/s at 3 T of sustained activity (rest: its deviation), or the "
        "published one of a task at the field.",
    )
    nuisance: Literal["typical", "published"] | ScannerTwinNuisanceSchema | None = Field(
        None,
        description="typical: every nuisance at the library's sizes for 3 T. published: those that were "
        "measured, at the field. Unset: none.",
    )
    networks: list[Literal["default_mode", "motor", "visual"]] | None = Field(
        None, min_length=1, description="Regions along the cortex in place of the discs.", **_LATE
    )  # fmt: skip
    reach_mm: Positive | None = Field(
        None, description="How far a region of a network goes along the cortex; unset: 20.", **_LATE
    )  # fmt: skip
    outside: Literal["refuse", "drop", "move"] = Field(
        "refuse",
        description="A node of a network that the slices do not hold: refuse the item, leave its region "
        "empty, or move it into the nearest cortex of the slices.",
        **_LATE,
    )
    relative_amplitudes: list[float] | None = Field(
        None, description="Factor on the amplitude of each region; below 0: a fall.", **_LATE
    )  # fmt: skip
    amplitude_spread: tuple[float, float] = Field(
        (0.0, 0.0), description="Of the amplitude between patients, between regions.", **_LATE
    )  # fmt: skip
    veins: ScannerTwinVeinsSchema | None = Field(None, description="Draining veins.", **_LATE)
    balloon: ScannerTwinBalloonSchema | None = Field(
        None, description="Blood flow and volume behind the response; unset: R2* alone.", **_LATE
    )  # fmt: skip
    echo_times_ms: tuple[Positive, ...] | None = Field(
        None, min_length=2,
        description="Several echoes per excitation, the first at te_ms: [echoes x volumes, H, W], echo by "
        "echo.",
        **_LATE,
    )  # fmt: skip
    eeg: ScannerTwinEegSchema | None = Field(
        None, description="EEG recorded with the run; unset: none.", **_LATE
    )  # fmt: skip

    @model_validator(mode="after")
    def read_in_full(self) -> ScannerTwinFunctionalSchema:
        where, rest = "scanner_twin.functional", not self.paradigm.takes_regions
        if self.networks is None and (self.outside != "refuse" or self.reach_mm is not None):
            raise ValueError(f"{where}: outside and reach_mm are read with networks only")
        if self.networks is not None:
            if len(set(self.networks)) != len(self.networks):
                raise ValueError(f"{where}.networks names one twice: {self.networks}")
            disc = type(self).model_fields["radius_mm"].default
            if self.regions is not None or self.radius_mm != disc:
                raise ValueError(f"{where}: networks reads reach_mm, not regions and radius_mm")
            if isinstance(self.paradigm, ScannerTwinRestSchema):
                self.paradigm.check_networks(where, tuple(self.networks))
        if rest and self.amplitude_per_s == "published":
            raise ValueError(f"{where}.amplitude_per_s: published is that of a task, not of rest")
        if not all(0 <= v < 1 for v in self.amplitude_spread):
            raise ValueError(f"{where}.amplitude_spread: two numbers in [0, 1)")
        return self

    def moves(self) -> bool:
        n = self.nuisance
        return isinstance(n, str) or (n is not None and n.motion is not None)

    def disturbed_by(self, prefixes: tuple[str, ...]) -> bool:
        """Whether a nuisance whose name starts with one of ``prefixes`` is on."""
        if self.nuisance is None or isinstance(self.nuisance, str):
            return self.nuisance is not None
        if self.nuisance.noise is not None and "respiration" in prefixes:
            return True
        sizes = self.nuisance.model_dump(exclude={"motion", "noise"})
        return any(k.startswith(prefixes) and bounds(v)[1] > 0 for k, v in sizes.items())


def volume_s(config: Any, protocol: Any) -> float:
    """Seconds per volume: the TR of an echo-planar scan, a line per TR and slice otherwise."""
    if protocol.family in PLANAR:
        return protocol.tr_ms * 1e-3
    return config.functional.slices * config.matrix * protocol.tr_ms * 1e-3


def check_functional(config: Any) -> None:
    """Refuse what a series does not read, and a run too short for its paradigm."""
    if (row := config.functional) is None:
        return
    where = "scanner_twin (item: series)"
    if config.play_sum == "shared" and config.item_mix is not None:
        raise ValueError(
            "scanner_twin.play_sum: shared serves item: series alone, not item_mix: leave it unset"
        )
    if other := sorted({p for p in config.patients if p.split("/")[0] != "brain"}):
        raise ValueError(f"{where}: activation is simulated in a brain only, got patients {other}")
    if config.corrects is None:
        raise ValueError(
            f"{where}: scanner_twin.corrects must name what the target lacks, such as [noise] or [b0]"
        )
    if row.regions is not None and not row.paradigm.takes_regions:
        raise ValueError(
            "scanner_twin.functional.regions is not read by paradigm rest, which sets them"
        )
    if row.hrf is not None and not row.paradigm.takes_regions:
        raise ValueError("scanner_twin.functional.hrf is not read by paradigm rest: it has no task")
    check_published(config)
    check_echoes(config)
    check_eeg(config)
    for name, p in config.protocols.items():
        _check_protocol(f"scanner_twin.protocols.{name}", p)
        run = row.volumes * volume_s(config, p)
        need = row.paradigm.least_s()
        if run < need:
            raise ValueError(
                f"scanner_twin.functional: a run of {run:g} s ({row.volumes} volumes of {name}) does "
                f"not hold the {need:g} s its paradigm needs at least"
            )
    if config.scan_sum != "auto":
        raise ValueError(f"{where} does not read scanner_twin.scan_sum: {config.scan_sum}")
    for name, scanner in config.scanners.items():
        # Every line is sampled, so no share of them is the calibration's.
        if scanner.center_fraction != type(scanner).model_fields["center_fraction"].default:
            raise ValueError(f"{where} does not read scanner_twin.scanners.{name}.center_fraction")
        if scanner.offset_mm != 0:
            raise ValueError(
                f"{where} does not read scanner_twin.scanners.{name}.offset_mm: its slices are "
                "centred on the isocentre"
            )
        if scanner.errors is not None and scanner.errors.motion is not None:
            raise ValueError(
                f"scanner_twin.scanners.{name}.errors.motion is not read by item: series; the head "
                "moves between volumes: functional.nuisance.motion"
            )


def _check_protocol(where: str, p: Any) -> None:
    if p.family not in FAMILIES:
        raise ValueError(f"{where}: item: series repeats one of {FAMILIES}, not {p.family}")
    if p.flip_deg is None:
        raise ValueError(f"{where}: item: series needs flip_deg")
    fields = type(p).model_fields
    if unread := [k for k in ("dummies", "min_amplitude") if getattr(p, k) != fields[k].default]:
        raise ValueError(f"{where}: item: series does not read {unread}")
