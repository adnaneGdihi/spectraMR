"""How ``quality_matching.match_spacing`` imposes the target voxel size."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from spectramr.config.schemas.strictness import StrictSchema

__all__ = ["SpacingResampleConfig"]

#: Fitted on 3 T high- and low-resolution scans of the same people (T1w and T2w, same value).
_MEASURED_APODIZATION = 0.6


class SpacingResampleConfig(StrictSchema):
    """The in-plane operator; through-plane is always an average over the thicker slice."""

    method: Literal["area", "kspace"] = Field(
        default="area",
        description=(
            "'area' (default) averages the source voxels inside each target voxel. 'kspace' "
            "keeps the k-space extent of the target voxel and windows it, as an acquisition "
            "at that resolution does."
        ),
    )
    apodization: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Strength of the Hamming window over the kept k-space, 0 (hard cut, rings) to 1. "
            "None means 0.6 with method='kspace', the value that fitted 3 T low-resolution "
            "scans of a Philips scanner. Rejected with method='area', which has no window."
        ),
    )

    @model_validator(mode="after")
    def _window_needs_kspace(self) -> SpacingResampleConfig:
        if self.method == "area" and self.apodization is not None:
            raise ValueError(
                "spacing_resample.apodization is read only with method: kspace; an area "
                "average has no k-space window."
            )
        return self

    def resolved(self) -> dict[str, Any]:
        """Keyword arguments of ``resample_to_spacing``, and what the artifact records."""
        if self.method == "area":
            return {"method": "area"}
        value = _MEASURED_APODIZATION if self.apodization is None else self.apodization
        return {"method": self.method, "apodization": float(value)}
