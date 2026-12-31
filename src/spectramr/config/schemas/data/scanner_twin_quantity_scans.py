"""``data.scanner_twin.quantity.scan``: the scans of a nucleus or a quantity beside the proton images.
SIMULATED; the values of tissue are those of ``spectramr_io``, which each scan asks and never restates.

A number of the patient may be a range, from which the seed of the patient draws one value."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_paradigm import Positive, Size

__all__ = [
    "CarbonScanSchema",
    "DefectSchema",
    "DepotSchema",
    "ElastographyScanSchema",
    "FluorineScanSchema",
    "FocusSchema",
    "NeedleSchema",
    "RatesSchema",
    "SodiumScanSchema",
    "StiffnessSchema",
    "T1rhoScanSchema",
    "ThermalSchema",
    "ThermometryScanSchema",
    "VentilationScanSchema",
    "XenonScanSchema",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_Three = tuple[float, float, float]
_Window = tuple[float, float]


class SodiumScanSchema(BaseModel):
    """Sodium-23: one image, its density that of the sodium in the tissue."""

    model_config = _FROZEN

    kind: Literal["sodium"]
    concentrations: dict[str, Size] = Field(
        default_factory=dict,
        description="mmol/l by tissue, in place of the library's, or where it holds none.",
    )

    @property
    def images(self) -> int:
        return 1


class T1rhoScanSchema(BaseModel):
    """One image per spin-lock time, at 3 T."""

    model_config = _FROZEN

    kind: Literal["t1rho"]
    lock_ms: tuple[Annotated[float, Field(ge=0)], ...] = Field(
        min_length=2, description="Lock time of each image."
    )
    lock_hz: float = Field(500.0, gt=0, description="Nominal field of the lock.")
    lock: Literal["simple", "rotary_echo"] = Field(
        "simple", description="rotary_echo turns the lock round half way, against errors of B1."
    )
    t1rho_ms: dict[str, Positive] = Field(
        default_factory=dict, description="T1rho by tissue, in place of the library's."
    )

    @property
    def images(self) -> int:
        return len(self.lock_ms)


class StiffnessSchema(BaseModel):
    """The shear modulus of one tissue at the frequency of the wave."""

    model_config = _FROZEN

    storage_pa: Positive
    loss_pa: Size


class ElastographyScanSchema(BaseModel):
    """A shear wave from outside, imaged with both signs of a motion-encoding gradient."""

    model_config = _FROZEN

    kind: Literal["elastography"]
    frequency_hz: float = Field(60.0, gt=0, description="Frequency of the wave.")
    amplitude_um: Positive = Field(20.0, description="Motion of the driven rim.")
    driver: Literal["all", "back", "front", "right"] = Field(
        "all", description="Part of the rim that is shaken."
    )
    density: float = Field(1000.0, gt=0, description="Density of all tissue, kg/m^3.")
    offsets: int = Field(4, ge=3, description="Images over one period of the wave.")
    encoding_mt_m: float = Field(30.0, gt=0, description="Amplitude of the encoding gradient.")
    encoding_cycles: int = Field(1, ge=1, description="Periods of the encoding gradient.")
    encoding_hz: float | None = Field(
        None, gt=0, description="Frequency of the encoding gradient; unset: that of the wave."
    )
    stiffness: dict[str, StiffnessSchema] = Field(
        default_factory=dict, description="Moduli by tissue, in place of the library's."
    )

    @property
    def images(self) -> int:
        return 2 * self.offsets


class FocusSchema(BaseModel):
    """The focus of ultrasound or light, a Gaussian about a drawn place of the tissue."""

    model_config = _FROZEN

    kind: Literal["focus"]
    tissues: tuple[str, ...] = Field(min_length=1, description="Labels the focus lies in.")
    sigma_mm: Positive = Field(4.0, description="Width in the slice, one standard deviation.")
    length_mm: Positive = Field(8.0, description="The same across the slice.")
    peak_w_ml: Positive = Field(description="Power at the centre.")
    on_s: _Window = Field(description="Start and end of the heating.")


class NeedleSchema(BaseModel):
    """An ablation needle in the slice, its tip at a drawn place of the tissue."""

    model_config = _FROZEN

    kind: Literal["needle"]
    tissues: tuple[str, ...] = Field(min_length=1, description="Labels the tip lies in.")
    watts: Positive = Field(description="Power of the tip.")
    on_s: _Window = Field(description="Start and end of the heating.")
    length_mm: Positive = Field(100.0, description="From the tip to the end outside.")
    active_mm: float = Field(20.0, gt=0, description="Part of the shaft that heats.")
    radius_mm: float = Field(0.8, gt=0, description="Radius of the shaft.")
    reach_mm: float = Field(3.0, gt=0, description="Width of the heat about the metal.")
    metal: str = Field("titanium", description="Metal, by the names of the library.")


class ThermalSchema(BaseModel):
    """How one tissue keeps and passes on heat."""

    model_config = _FROZEN

    density: Positive = Field(description="kg/m^3.")
    capacity: Positive = Field(description="J/kg/K.")
    conductivity: Positive = Field(description="W/m/K.")
    perfusion: Size = Field(description="Blood per volume of tissue, 1/s.")


class ThermometryScanSchema(BaseModel):
    """One image per time of a heating, whose phase shows the temperature."""

    model_config = _FROZEN

    kind: Literal["thermometry"]
    image_times_s: tuple[Annotated[float, Field(ge=0)], ...] = Field(
        min_length=2, description="Time of each image; the first is the reference."
    )
    source: Annotated[FocusSchema | NeedleSchema, Field(discriminator="kind")]
    core_c: float = Field(37.0, gt=0, description="Temperature before the heating.")
    drift_hz: float = Field(
        0.0, description="Drift of the static field from the first image to the last, linear."
    )
    thermal: dict[str, ThermalSchema] = Field(
        default_factory=dict, description="Heat in a tissue, in place of the library's."
    )

    @property
    def images(self) -> int:
        return len(self.image_times_s)


class RatesSchema(BaseModel):
    """What one tissue makes of the pyruvate, 1/s, and how much of it arrives."""

    model_config = _FROZEN

    kpl: Size
    kpb: Size = 0.0
    delivery: Size = Field(1.0, description="Over that of grey matter.")


class CarbonScanSchema(BaseModel):
    """Hyperpolarised pyruvate: images of pyruvate, lactate and bicarbonate at each time. The protocol
    is an ``echo_planar``; its ``tr_ms`` is the time between two frames."""

    model_config = _FROZEN

    kind: Literal["carbon"]
    frames: int = Field(12, ge=3, description="Times at which each metabolite is imaged.")
    start_s: float = Field(5.0, ge=0, description="First image after the injection.")
    flips_deg: _Three = Field((15.0, 30.0, 30.0), description="Pyruvate, lactate, bicarbonate.")
    t1_s: _Three = (30.0, 25.0, 15.0)
    t2_ms: _Three = (300.0, 300.0, 300.0)
    peak_mm_s: Positive = Field(0.1, description="Highest delivery to grey matter, mM/s.")
    arrival_s: Size = Field(4.0, description="Arrival of the bolus.")
    peak_s: Positive = Field(6.0, description="From the arrival to the highest delivery.")
    shape: float = Field(2.0, gt=0, description="Exponent of the bolus.")
    polarisation: Positive = 0.2
    rates: dict[str, RatesSchema] = Field(
        default_factory=dict, description="Rates by tissue, in place of the library's."
    )

    @property
    def images(self) -> int:
        return 3 * self.frames


class DefectSchema(BaseModel):
    """Balls of poor lung at drawn places."""

    model_config = _FROZEN

    count: tuple[Annotated[int, Field(ge=0)], int] = Field((0, 3), description="Fewest and most.")
    radius_mm: Positive = (15.0, 40.0)
    ventilation: Size = Field((0.0, 0.7), description="Gas that reaches it, over healthy lung.")
    membrane: Size = Field(1.0, description="Uptake of the barrier, over healthy lung.")
    blood: Size = Field(1.0, description="Uptake of the red cells, over healthy lung.")


class XenonScanSchema(BaseModel):
    """Hyperpolarised xenon-129: an image of the gas and one of what the lungs have dissolved. The
    protocol is a ``gradient_echo`` with ``ideal_spoiling``; its ``flip_deg`` is that of the gas."""

    model_config = _FROZEN

    kind: Literal["xenon"]
    dissolved_flip_deg: float = Field(20.0, gt=0, le=90)
    dose_ml: Positive = 300.0
    polarisation: Positive = 0.3
    lung_ml: Positive = 3500.0
    dissolved: Positive = Field(0.015, description="Dissolved xenon over that of the gas.")
    blood_over_barrier: Positive = Field(
        0.43, description="Xenon in red cells over that in the barrier."
    )
    refill_ms: Positive = Field(20.0, description="Time in which the gas fills both.")
    t2_star_ms: _Three | None = Field(
        None, description="Gas, barrier, red cells; unset: the library's, of 1.5 T alone."
    )
    defects: DefectSchema | None = None

    @property
    def images(self) -> int:
        return 2


class VentilationScanSchema(BaseModel):
    """Proton images of the lungs through quiet breathing."""

    model_config = _FROZEN

    kind: Literal["ventilation"]
    frames: int = Field(12, ge=5)
    interval_s: float = Field(0.4, gt=0, description="Time between two images.")
    period_s: Positive = Field(4.8, description="Length of a breath.")
    rest_ml: Positive = Field(2800.0, description="Both lungs at the end of expiration.")
    tidal_ml: Positive = Field(500.0, description="What a breath adds.")
    defects: DefectSchema | None = None

    @property
    def images(self) -> int:
        return self.frames


class DepotSchema(BaseModel):
    """Labelled cells in discs at drawn places of the tissue."""

    model_config = _FROZEN

    tissues: tuple[str, ...] = Field(min_length=1, description="Labels a depot is centred in.")
    count: tuple[Annotated[int, Field(ge=0)], int] = Field((1, 1), description="Fewest and most.")
    radius_mm: Positive = 10.0
    cells_per_ml: Positive = 1e7
    spins_per_cell: float = Field(5e12, gt=0, description="Fluorine atoms given to each cell.")
    hours: Size = Field(0.0, description="Since the labelling.")


class FluorineScanSchema(BaseModel):
    """Fluorine-19 of labelled cells, beside a reference tube outside the patient."""

    model_config = _FROZEN

    kind: Literal["fluorine"]
    depots: DepotSchema
    tube_mm: tuple[float, float] | None = Field(
        None, description="Centre (x, y) of the tube; unset: the corner of the field of view."
    )
    tube_radius_mm: float = Field(8.0, gt=0)
    tube_fluorine_mm: float = Field(50.0, gt=0, description="Fluorine in the tube, mmol/l.")
    t1_ms: float = Field(400.0, gt=0)
    t2_ms: float = Field(100.0, gt=0)

    @property
    def images(self) -> int:
        return 1
