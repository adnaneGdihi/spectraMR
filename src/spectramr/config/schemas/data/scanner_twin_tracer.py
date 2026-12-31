"""``data.scanner_twin.tracer``: the images of ``item: tracer``, taken one after the other while a bolus of
contrast agent passes or at several delays after blood was labelled. SIMULATED; every blood flow, volume
and time is an ASSUMPTION of ``spectramr_io`` unless given."""

from __future__ import annotations

from typing import Annotated, Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row, drawn_fields
from spectramr.config.schemas.data.scanner_twin_grid import fov_of, pair
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_trajectories import PLANAR
from spectramr.core.native_extension import extension_submodule
from spectramr.core.tracer_series import tracer_series

__all__ = [
    "TRACER_MAPS",
    "ScannerTwinBolusSchema",
    "ScannerTwinDelaysSchema",
    "ScannerTwinTracerSchema",
    "check_tracer",
    "image_times_s",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_KEY = "scanner_twin.tracer"
_Positive = Annotated[float, Field(gt=0)]
_Share = Annotated[float, Field(ge=0)]
_Tissues = dict[str, Annotated[float, Field(ge=0)]]


class _TracerMap(NamedTuple):
    #: The ``agent.kind`` that defines the map.
    kinds: tuple[str, ...]
    #: A target is the map over this, so that it lies near [0, 1] like an image.
    full_scale: float
    unit: str


#: The targets that are one map.
TRACER_MAPS: dict[str, _TracerMap] = {
    "cbf": _TracerMap(("bolus", "labelled_blood"), 100.0, "ml / 100 g / min"),
    "cbv": _TracerMap(("bolus",), 10.0, "ml / 100 g"),
    "mtt_s": _TracerMap(("bolus",), 10.0, "s"),
    "arrival_s": _TracerMap(("bolus", "labelled_blood"), 5.0, "s"),
}


class ScannerTwinBolusSchema(BaseModel):
    """The first pass of a contrast bolus (dynamic susceptibility contrast)."""

    model_config = _FROZEN

    kind: Literal["bolus"]
    images: int = Field(40, ge=2, le=500, description="Images, one after the other.")
    dose: float = Field(0.1, ge=0, description="mmol per kg.")
    start_s: float = Field(10.0, ge=0, description="When it reaches the arteries of the brain.")
    weight_kg: _Positive = Field(70.0, description="Of the patient.")
    output_l_min: _Positive = Field(6.0, description="Cardiac output.")
    shape: _Positive = Field(3.0, description="Exponent of the gamma-variate input.")
    scale_s: _Positive = Field(1.5, description="Its time scale: it peaks after shape x scale_s.")
    residue: Literal["exponential", "box", "triangle"] = Field(
        "exponential", description="What is left in a tissue after an instant input."
    )
    leakage: bool = Field(
        False, description="The agent crosses a leaky barrier and shortens T1 and T2 there."
    )
    permeability: dict[str, tuple[_Share, _Share, _Share]] | None = Field(
        None, json_schema_extra=LATE,
        description="leakage: per tissue the transfer constant (1/min) and the shares of extracellular "
        "space and plasma, in the place of the library's.",
    )  # fmt: skip
    cbf: _Tissues | None = Field(None, description="Blood flow per tissue, ml / 100 g / min.")
    cbv: _Tissues | None = Field(None, description="Blood volume per tissue, ml / 100 g.")
    arrival_s: _Tissues | None = Field(None, description="Delay after the artery per tissue.")

    @model_validator(mode="after")
    def read_with_leakage(self) -> ScannerTwinBolusSchema:
        if self.permeability is not None and not self.leakage:
            raise ValueError(f"{_KEY}.agent.permeability is read with leakage: true")
        return self


class ScannerTwinDelaysSchema(BaseModel):
    """A control and a label image at each delay after blood was labelled (arterial spin labelling)."""

    model_config = _FROZEN

    kind: Literal["labelled_blood"]
    delays_s: tuple[Annotated[float, Field(ge=0)], ...] = Field(
        (0.5, 1.0, 1.5, 2.0, 2.5, 3.0), min_length=1,
        description="From the end of a pseudo-continuous label, or from the pulse of a pulsed one.",
    )  # fmt: skip
    label_s: _Positive = Field(1.8, description="Duration of the label.")
    labelling: Literal["pseudo_continuous", "pulsed"] = Field(
        "pseudo_continuous", description="How the blood is labelled."
    )
    efficiency: float | None = Field(
        None, gt=0, le=1, description="Unset: the library's for the labelling."
    )
    cbf: _Tissues | None = Field(None, description="Blood flow per tissue, ml / 100 g / min.")
    arrival_s: _Tissues | None = Field(None, description="Transit time per tissue.")

    @property
    def images(self) -> int:
        return 2 * len(self.delays_s)


class ScannerTwinTracerSchema(BaseModel):
    """The images and what a network learns from them."""

    model_config = _FROZEN

    agent: Annotated[
        ScannerTwinBolusSchema | ScannerTwinDelaysSchema, Field(discriminator="kind")
    ] = Field(description="What makes the images differ.")
    target: Literal["series", "cbf", "cbv", "mtt_s", "arrival_s"] = Field(
        "series",
        description="series: the images, noise-free and fully sampled. The others: one map over a "
        "fixed full scale (cbf 100 ml / 100 g / min, cbv 10 ml / 100 g, mtt_s 10 s, arrival_s 5 s).",
    )
    line_sampling: Literal["same", "per_image"] = Field(
        "same", description="Lines of the images: the same ones, or drawn for each image."
    )


def image_times_s(config: Any, protocol: Any) -> tuple[float, ...]:
    """When the middle of each image of a bolus is read, seconds after the first excitation."""
    shots = 1
    if protocol.family not in PLANAR:
        shots = -(-pair(config.matrix)[0] // (protocol.echo_train or 1))
    each = shots * protocol.tr_ms * 1e-3
    middle = (shots - 1) / 2 * protocol.tr_ms * 1e-3 + protocol.te_ms * 1e-3
    return tuple(middle + i * each for i in range(config.tracer.agent.images))


def _check_times(config: Any) -> None:
    agent = config.tracer.agent
    for name, p in config.protocols.items():
        if agent.kind == "bolus":
            last = image_times_s(config, p)[-1]
            if last <= (peak := agent.start_s + agent.shape * agent.scale_s):
                raise ValueError(
                    f"{_KEY}.agent: {agent.images} images of {name} end at {last:.1f} s, before the "
                    f"bolus peaks at {peak:.1f} s"
                )
            continue
        labelled = agent.label_s if agent.labelling == "pseudo_continuous" else 0.0
        need = (labelled + max(agent.delays_s)) * 1e3 + p.te_ms
        if p.tr_ms < need:
            raise ValueError(
                f"scanner_twin.protocols.{name}.tr_ms: {p.tr_ms:g} does not hold the label, the longest "
                f"delay of {_KEY}.agent and the echo: {need:g} ms"
            )


def _ask_library(config: Any) -> None:
    patients = extension_submodule(_KEY, "patient_twin", ("PatientSpec", "render_patient"))
    row = config.tracer
    for field_t in drawn_fields(config):
        maps = patients.render_patient(
            patients.PatientSpec("brain", "healthy", 0), matrix=config.matrix,
            fov_mm=fov_of(config, "brain"), field_t=field_t,
        )  # fmt: skip
        try:
            tracer_series(maps, row.agent, (0.0,))
        except ValueError as exc:
            raise ValueError(f"{_KEY}.agent at {field_t:g} T: {exc}") from exc


def check_tracer(config: Any) -> None:
    """Refuse a map the images do not define, and what they are not simulated with."""
    if (row := config.tracer) is None:
        return
    if other := sorted(p for p in config.patients if class_row(p)[0] != "brain"):
        raise ValueError(f"{_KEY}: blood flow is known in a brain only, got patients {other}")
    if row.target != "series" and row.agent.kind not in TRACER_MAPS[row.target].kinds:
        kinds = " or ".join(TRACER_MAPS[row.target].kinds)
        raise ValueError(f"{_KEY}.target: {row.target} is defined by agent.kind: {kinds}")
    if moving := [n for n, s in config.scanners.items() if s.errors and s.errors.motion]:
        raise ValueError(
            f"{_KEY}: scanners.{moving[0]}.errors.motion starts anew in each scan, so it is not the "
            "motion of a patient through the images"
        )
    _check_times(config)
    _ask_library(config)
