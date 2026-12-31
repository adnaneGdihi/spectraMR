"""``data.mixed.simulated_input``: measured pairs whose input is replaced by a simulated scan."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectramr.config.schemas.data.scanner_twin_grid import fov_of
from spectramr.config.schemas.data.scanner_twin_grid import pair as twin_grid

__all__ = ["SimulatedInputSchema", "check_simulated_input", "simulated_pixel"]


class SimulatedInputSchema(BaseModel):
    """A new SIMULATED low-field scan of the target for a drawn share of the training slices."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    protocol: str = Field(description="The low-field protocol whose voxels, blur and noise act.")
    share: float = Field(
        gt=0.0, le=1.0, description="Share of the real training slices whose input is simulated."
    )
    contrast_fit: dict[str, str] = Field(
        min_length=1,
        description="Contrast of data.mixed.real.pairing.contrasts -> the contrast of the protocol "
        "whose measured blur and noise it takes.",
    )
    noise_scale: tuple[float, float] = Field(
        (1.0, 1.0), description="Range of the noise SD, over the protocol's; drawn per slice."
    )
    blur_scale: tuple[float, float] = Field(
        (1.0, 1.0), description="Range of the blur, over the protocol's; drawn per slice."
    )

    @field_validator("noise_scale", "blur_scale")
    @classmethod
    def _ordered(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 0.0 <= value[0] <= value[1] < float("inf"):
            raise ValueError(f"must be 0 <= low <= high, got {value}")
        return value


def simulated_pixel(twin: Any) -> tuple[float, float]:
    """``(row, column)`` in mm of a simulated brain slice, which the real slices share."""
    rows, columns = twin_grid(twin.matrix)
    height, width = fov_of(twin, "brain")
    return height / rows, width / columns


def check_simulated_input(data: Any, real: Any, paired: bool) -> None:
    """Refuse a real side whose input the step cannot make from its target."""
    step = data.mixed.simulated_input
    if step is None:
        return
    if not paired:
        raise ValueError("data.mixed.simulated_input needs data.mixed.real of measured image pairs")
    if (mode := real.pairing.bidirectional_mode) != "ulf_to_hf":
        raise ValueError(
            "data.mixed.simulated_input makes a low-field input from a high-field target: "
            f"data.mixed.real.pairing.bidirectional_mode must be ulf_to_hf, got {mode!r}"
        )
    served, named = set(real.pairing.contrasts or ()), set(step.contrast_fit)
    if served != named:
        raise ValueError(
            f"data.mixed.simulated_input.contrast_fit names {sorted(named)}, and "
            f"data.mixed.real.pairing.contrasts are {sorted(served)}"
        )
