"""``training.calibrated_qmap``: the gain model of ``CalibratedQMapStrategy`` (exp 32, direction 1).

``gain_mode: calibrated`` fixes the per-series gain ratios the series-gain gate measured
(``series_gain``) and learns one global scale; ``projected`` fits a gain per image, softly
tied by ``gain_ratio_prior``. The strategy reads the block through
``qmap_settings.resolve_calibrated_qmap``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "CalibratedQMapConfigSchema",
    "GainRatioPriorSchema",
    "GainRatioSchema",
]

Series = Literal["T1", "T2", "FLAIR"]


class GainRatioSchema(BaseModel):
    """One series' gain ratio to T1: the gate's median and its log-normal spread."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    median: float = Field(gt=0.0, description="Median gain ratio to T1 (> 0).")
    std_log: float = Field(gt=0.0, description="Spread of the log ratio (> 0).")


class GainRatioPriorSchema(BaseModel):
    """A prior on each image's T2/T1 and FLAIR/T1 gain ratios (``qmap_gauge_prior``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    weight: float = Field(
        default=1.0, gt=0.0, description="Weight of the prior; omit the block for none."
    )
    T2: GainRatioSchema
    FLAIR: GainRatioSchema


class CalibratedQMapConfigSchema(BaseModel):
    """The gain model the calibrated q-map render loss fits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gain_mode: Literal["calibrated", "projected"] = Field(
        description="'calibrated' fixes the gate's gain ratios and learns one global scale; "
        "'projected' fits a gain per image (the image-domain control)."
    )
    series_gain: dict[Series, float] | None = Field(
        default=None,
        description="Per-series gains from the series-gain gate; required by gain_mode "
        "'calibrated' (all of T1, T2, FLAIR, each > 0), refused otherwise.",
    )
    contrast_dropout: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Probability of hiding each input series in training; 1 would hide all.",
    )
    gain_ratio_prior: GainRatioPriorSchema | None = Field(
        default=None,
        description="Gauge prior on the per-image gain ratios; gain_mode 'projected' only.",
    )

    @model_validator(mode="after")
    def _gains_follow_the_mode(self) -> CalibratedQMapConfigSchema:
        if self.gain_mode == "calibrated":
            gains = self.series_gain or {}
            if set(gains) != {"T1", "T2", "FLAIR"}:
                raise ValueError(
                    f"series_gain must name ('T1', 'T2', 'FLAIR') under gain_mode='calibrated', "
                    f"got {sorted(gains)}"
                )
            if any(v <= 0 for v in gains.values()):
                raise ValueError("series_gain values must be > 0")
            if self.gain_ratio_prior is not None:  # calibrated fixes the ratios
                raise ValueError("gain_ratio_prior applies to gain_mode='projected'")
        elif self.series_gain is not None:
            raise ValueError(
                "series_gain applies to gain_mode='calibrated'; projected fits its own"
            )
        return self
