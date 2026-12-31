"""``data.scanner_twin.spin_physics``: what the spins of a played scan do besides relaxing. The pools and
their assumptions are those of ``spectramr_io.spin_compartments``. SIMULATED."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_saturation_vary import PoolValuesSchema

__all__ = [
    "ScannerTwinBloodHistorySchema",
    "ScannerTwinExchangeSchema",
    "ScannerTwinFibresSchema",
    "ScannerTwinLabelledBloodSchema",
    "ScannerTwinPerfusedSchema",
    "ScannerTwinSpinPhysicsSchema",
    "ScannerTwinTensorSchema",
    "leaves_plane",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_Time = Annotated[float, Field(gt=0)]
#: One value for every tissue, or one per tissue in place of the library's.
_PerTissue = Annotated[float, Field(ge=0)] | dict[str, Annotated[float, Field(ge=0)]]


class ScannerTwinExchangeSchema(PoolValuesSchema):
    """Water that exchanges with bound protons and solutes, which the pulses of the sequence saturate."""

    kind: Literal["exchange"]


class ScannerTwinFibresSchema(BaseModel):
    """Water in the axons of crossing fibres and water between them."""

    model_config = _FROZEN

    kind: Literal["fibres"]
    layout: Literal["anatomical", "synthetic"] = Field(
        "anatomical", description="How the fibres run."
    )
    populations: int = Field(3, ge=1, le=3, description="Most fibre directions in a cell.")
    axon_share: dict[str, float] | None = Field(
        None, description="Share of the water in axons per tissue, in place of the library's."
    )
    kurtosis: dict[str, float] | None = Field(
        None, description="Kurtosis per tissue without fibres, in place of the library's."
    )
    axon_radius_um: float | None = Field(
        None, gt=0, description="Lets the water in axons diffuse across them; needs gradient_ms."
    )
    cells: dict[str, tuple[float, float]] | None = Field(
        None,
        description="Tissue without fibres to (share, radius in um) of its water in spheres; needs "
        "gradient_ms.",
    )
    gradient_ms: tuple[_Time, _Time] | None = Field(
        None, description="Length and separation of the diffusion gradients, for the restriction."
    )
    residence_ms: _Time | None = Field(
        None, description="Time water stays in an axon; unset: it does not exchange."
    )
    dispersion: float = Field(
        0.0, ge=0, lt=1, description="Orientation dispersion index of a population."
    )
    t1_ms: tuple[_Time, _Time] | None = Field(
        None, description="T1 inside and outside the axons; unset: that of the tissue."
    )
    t2_ms: tuple[_Time, _Time] | None = Field(None, description="As t1_ms.")


class ScannerTwinPerfusedSchema(BaseModel):
    """Tissue and the blood of its capillaries, through every pulse; ``ivim`` is exact at one b-value."""

    model_config = _FROZEN

    kind: Literal["perfused"]
    fraction: _PerTissue | None = Field(
        None, description="Share of the blood; unset: the library's per tissue."
    )
    d_star: float = Field(0.01, gt=0, description="Pseudo-diffusion of the blood, mm^2/s.")
    t1_ms: _Time | None = Field(None, description="T1 of the blood; unset: that of the tissue.")
    t2_ms: _Time | None = Field(None, description="As t1_ms.")
    residence_ms: _Time | None = Field(
        None, description="Time water stays in a capillary; unset: it does not exchange."
    )


class ScannerTwinTensorSchema(BaseModel):
    """The tensor field of ``diffusion_tensor`` under every gradient, not under the b-tensor alone."""

    model_config = _FROZEN

    kind: Literal["tensor"]


class ScannerTwinLabelledBloodSchema(BaseModel):
    """The blood of a protocol with ``asl``, labelled before each excitation, that arrives while the
    sequence plays; ``asl_label_s`` and ``asl_delay_s`` time it."""

    model_config = _FROZEN

    kind: Literal["pseudo_continuous", "pulsed"] = Field(
        "pseudo_continuous", description="pulsed: asl_delay_s runs from the labelling pulse."
    )
    efficiency: float | None = Field(
        None, gt=0, le=1, description="Labelling efficiency; unset: the library's for the kind."
    )
    cbf: _PerTissue | None = Field(
        None, description="Blood flow, ml / 100 g / min; unset: the library's per tissue."
    )
    transit_s: _PerTissue | None = Field(
        None, description="Time until labelled blood arrives; unset: the library's per tissue."
    )


class ScannerTwinBloodHistorySchema(BaseModel):
    """The blood of ``blood_flow`` followed through every pulse, in place of its inflow and outflow."""

    model_config = _FROZEN

    bins: int = Field(15, ge=1, le=1024, description="Cuts of the slice along z.")
    velocities: int = Field(32, ge=1, le=1024, description="Speeds that make a laminar profile.")
    reach_ms: float | None = Field(
        None, ge=0, description="How long blood is followed out of the slice; unset: as long as "
        "one repetition asks.")  # fmt: skip


#: ``pools`` by ``kind``.
Pools = Annotated[
    ScannerTwinExchangeSchema
    | ScannerTwinFibresSchema
    | ScannerTwinPerfusedSchema
    | ScannerTwinTensorSchema,
    Field(discriminator="kind"),
]


class ScannerTwinSpinPhysicsSchema(BaseModel):
    """Every protocol is played by the sequence engine, spin echoes too, with what is set here, in the
    input and the target alike; only ``follow_motion`` is an error of the input."""

    model_config = _FROZEN

    pools: Pools | None = Field(None, description="The water of a cell as several pools.")
    labelled_blood: ScannerTwinLabelledBloodSchema | None = Field(
        None, description="Labelled blood of the asl protocols that arrives during the scan."
    )
    blood_history: ScannerTwinBloodHistorySchema | None = Field(
        None, description="Flowing blood followed through every pulse."
    )
    follow_motion: bool = Field(
        False,
        description="The patient of scanners.*.errors.motion moves on during pulses and readouts "
        "and through the slice, not from one excitation to the next.",
    )

    @model_validator(mode="after")
    def something_set(self) -> ScannerTwinSpinPhysicsSchema:
        if not any(getattr(self, name) for name in type(self).model_fields):
            raise ValueError(
                "scanner_twin.spin_physics sets nothing: name pools, labelled_blood, blood_history or "
                "follow_motion, or leave it out"
            )
        return self

    @property
    def mean_diffusivity(self) -> bool:
        """Whether an ADC target is the mean of a direction-dependent diffusion."""
        return self.pools is not None and self.pools.kind in ("fibres", "tensor")


def leaves_plane(config: Any) -> list[str]:
    """The motions out of the slice that a scan of one slice has no model of: those between the excitations.
    A patient followed through the scan may leave it."""
    if config.spin_physics is not None and config.spin_physics.follow_motion:
        return []
    return [
        f"scanner_twin.scanners.{name}.errors.motion.through_plane"
        for name, scanner in config.scanners.items()
        if scanner.errors and scanner.errors.motion and scanner.errors.motion.through_plane
    ]
