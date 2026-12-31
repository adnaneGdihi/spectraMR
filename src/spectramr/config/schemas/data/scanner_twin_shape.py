"""``data.scanner_twin.protocols``: the gradient system and the pulses of a written sequence, and how a
trajectory that leaves the Cartesian grid becomes an image."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_options import SEQUENCE
from spectramr.config.schemas.data.scanner_twin_pulses import PulsesSchema

__all__ = ["SequenceShapeSchema", "shaped"]


class SequenceShapeSchema(BaseModel):
    """Options of ``spectramr_io.sequence_library`` that shape a written sequence; unset: the
    library's own value."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    max_grad_mt_m: float | None = Field(
        None,
        gt=0,
        description="Gradient limit of the sequence; unset: 40 mT/m.",
        json_schema_extra=SEQUENCE,
    )
    max_slew_t_m_s: float | None = Field(
        None,
        gt=0,
        description="Slew limit of the sequence; unset: 150 T/m/s.",
        json_schema_extra=SEQUENCE,
    )
    pulse_ms: float | None = Field(
        None,
        gt=0,
        description="Length of each RF pulse; unset: 2 ms, of a spin echo without pulses 3 ms.",
        json_schema_extra=SEQUENCE,
    )
    rf_spoil_deg: float | None = Field(
        None,
        ge=0,
        lt=360,
        description="Quadratic RF phase increment of a spoiled gradient echo; unset: 117, 0: none.",
        json_schema_extra=SEQUENCE,
    )
    recon: Literal["gridding", "least_squares"] = Field(
        "gridding",
        description="radial, spiral and a file that is not Cartesian: how the images of the "
        "input and of the target are made. gridding: density-compensated adjoint. least_squares: ten "
        "steps of conjugate gradients, coil by coil.",
        json_schema_extra=SEQUENCE,
    )
    sequence: dict[str, Any] = Field(
        default_factory=dict,
        description="Further options of the family's writer (spectramr_io.sequence_library.family_options), such as "
        "partial_fourier, acceleration, acs_lines and edge_undersampling, which thin the input and not the target.",
        json_schema_extra=SEQUENCE,
    )
    image: int = Field(
        0,
        ge=0,
        description="Which image of a family that reads several: the echo of dixon, the frame of "
        "fingerprinting, the image of mp2rage, molli and late_gadolinium.",
        json_schema_extra=SEQUENCE,
    )
    pulses: PulsesSchema | None = Field(
        None,
        description="Play the RF pulses from their samples: slice profile, off-resonance under a pulse, "
        "designed pulses, offsets. Slower: 12.7 s against 0.6 s for an 8-echo train on a V100. Unset: rotations.",
        json_schema_extra=SEQUENCE,
    )


def shaped(row: Any) -> bool:
    """Whether ``row`` sets a limit or a pulse of its sequence instead of the library's."""
    names = ("max_grad_mt_m", "max_slew_t_m_s", "pulse_ms", "rf_spoil_deg")
    return any(getattr(row, name) is not None for name in names)
