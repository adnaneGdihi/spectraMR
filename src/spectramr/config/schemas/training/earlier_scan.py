"""``training.ssdu.earlier_scan``: reconstruct a new scan with the patient's earlier one."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["EarlierScanConfigSchema"]


class EarlierScanConfigSchema(BaseModel):
    """What the network sees of the earlier scan, and how a training pair is made from two repetitions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    use: bool = Field(
        default=True,
        description=(
            "Hand the earlier scan to the network. False hands it an empty one, in training and "
            "at validation: the control with the same network and the same training pairs."
        ),
    )
    scans: Literal[1, 2] = Field(
        default=1,
        description=(
            "How many earlier scans, averaged, the network sees. 1 needs data.target_mode: "
            "rep_pair. 2 averages both other repetitions and needs data.target_mode: "
            "phase_aligned_mean with data.nex_target_exclude_input: true. The change metrics "
            "then take the shape of a change from one of the two."
        ),
    )
    drop_probability: float = Field(
        default=0.1,
        ge=0.0,
        lt=1.0,
        description="Share of training slices whose earlier scan is emptied.",
    )
    max_shift_px: float = Field(
        default=1.0,
        ge=0.0,
        description="Largest in-plane shift, per axis, given to the earlier scan in training.",
    )
    max_rotation_deg: float = Field(
        default=1.0,
        ge=0.0,
        description="Largest in-plane rotation given to the earlier scan in training.",
    )
    change_probability: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Share of blob positions that change between the scans in training. The change is "
            "added to the measured lines of the new scan only. 0 trains on unchanged pairs."
        ),
    )
    max_relative_change: float = Field(
        default=0.3,
        gt=0.0,
        le=1.0,
        description="A change is drawn uniformly between minus and plus this share of the signal.",
    )
    blob_sigma_px: tuple[float, float] = Field(
        default=(1.5, 6.0),
        description="Range of the blob width, one draw per batch, in pixels.",
    )

    def pairing_defect(self, data: Any) -> str | None:
        """Why ``data`` does not serve this many earlier scans as the target; None when it does."""
        needs: dict[str, Any] = {"target_mode": "rep_pair"}
        if self.scans == 2:
            needs = {"target_mode": "phase_aligned_mean", "nex_target_exclude_input": True}
        found = {key: getattr(data, key) for key in needs}
        if found == needs:
            return None
        return f"training.ssdu.earlier_scan.scans: {self.scans} needs data {needs}, got {found}."

    @model_validator(mode="after")
    def _ordered_blob_range(self) -> EarlierScanConfigSchema:
        low, high = self.blob_sigma_px
        if not 0 < low <= high:
            raise ValueError(
                f"ssdu.earlier_scan.blob_sigma_px needs 0 < low <= high, got {self.blob_sigma_px}"
            )
        return self
