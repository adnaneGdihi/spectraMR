"""``data.scanner_twin.fibres``: crossing fibres, water in axons and cells, and kurtosis, as a
diffusion-weighted scan sees them. ``spectramr_io.tissue_fibres`` owns the model; its values are ASSUMPTIONS."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_labelled import GIVEN

__all__ = ["FibresSchema", "check_fibres"]

_KEY = "scanner_twin.fibres"


class FibresSchema(BaseModel):
    """What the voxels hold; the mean diffusivity stays that of the ADC map."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    layout: Literal["anatomical", "synthetic"] = Field(
        "anatomical",
        description="anatomical: the large systems of a brain. synthetic: smooth random directions, in "
        "any anatomy.",
    )
    populations: Literal[1, 2, 3] = Field(3, description="Most fibre directions in a cell.")
    axon_share: dict[str, float] | None = Field(
        None, description="Tissue to the share of its water in axons, in place of the library's."
    )
    kurtosis: dict[str, float] | None = Field(
        None, description="Tissue without fibres to its kurtosis, in place of the library's."
    )
    axon_radius_um: float | None = Field(
        None, gt=0, description="Radius of an axon; unset: no diffusion across it."
    )
    cells: dict[str, tuple[float, float]] | None = Field(
        None, description="Tissue without fibres to [share of its water in cells, radius in um]."
    )
    pulses_ms: tuple[float, float] | None = Field(
        None,
        description="[duration, separation] of the diffusion gradients, for axon_radius_um and cells.",
    )


def check_fibres(config: Any) -> None:
    """Refuse fibres that no scan sees, a second model of the same diffusion, and pulses that do not fit
    in the echo time."""
    if (row := config.fibres) is None:
        return
    if config.diffusion_tensor:
        raise ValueError(f"{_KEY} takes the place of scanner_twin.diffusion_tensor: declare one")
    if row.layout == "anatomical" and (
        other := sorted(p for p in config.patients if p.split("/")[0] != "brain")
    ):
        raise ValueError(f"{_KEY}.layout: anatomical is that of a brain, not of {other}")
    if real := [p for p in config.patients if p.split("/")[1] in GIVEN]:
        raise ValueError(f"{_KEY} is simulated in the twin's own patients, not in {real}")
    restricted = row.axon_radius_um is not None or bool(row.cells)
    if restricted != (row.pulses_ms is not None):
        raise ValueError(f"{_KEY}: axon_radius_um or cells go with pulses_ms")
    if row.pulses_ms is None:
        return
    for name in sorted({n for names in config.protocol_of.values() for n in names}):
        p = config.protocols[name]
        if p.file is None and p.b_value > 0 and sum(row.pulses_ms) > p.te_ms:
            raise ValueError(
                f"{_KEY}.pulses_ms {list(row.pulses_ms)} do not fit in te_ms {p.te_ms:g} of {name}"
            )
