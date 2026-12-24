"""Typed blocks of the ``compress_ptq`` and ``prune_static`` checkpoint operations.

Not to be confused with ``physics.coil_processing.compression``, which reduces the coil axis of
the data. These compress the trained *network*, after training, as operations on a checkpoint.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.enums import CompressionPruning, CompressionQuantization

ActivationCalibrator = Literal["max", "percentile"]
PinnedDtypeName = Literal["fp32", "fp16"]
_DEFAULT_PERCENTILE = 99.99
_DEFAULT_BATCHES = 32


class _Block(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CompressionQuantizationConfig(_Block):
    method: CompressionQuantization = CompressionQuantization.INT8_STATIC
    activation_calibrator: ActivationCalibrator = "percentile"
    activation_percentile: float = Field(default=_DEFAULT_PERCENTILE, gt=99.0, le=100.0)
    calibration_batches: int = Field(default=_DEFAULT_BATCHES, ge=1)

    @model_validator(mode="after")
    def _refuse_unread_knobs(self) -> Self:
        unread = []
        if self.method is CompressionQuantization.INT8_WEIGHT:
            unread = [
                k
                for k, default in (
                    ("activation_calibrator", "percentile"),
                    ("activation_percentile", _DEFAULT_PERCENTILE),
                    ("calibration_batches", _DEFAULT_BATCHES),
                )
                if getattr(self, k) != default
            ]
        elif self.activation_calibrator == "max" and self.activation_percentile != _DEFAULT_PERCENTILE:
            unread = ["activation_percentile"]
        if unread:
            raise ValueError(f"quantization knob(s) {unread} are unread for this method/calibrator")
        return self


class CompressionPrecisionConfig(_Block):
    pinned_dtype: PinnedDtypeName = "fp32"


class CompressionPruningConfig(_Block):
    method: CompressionPruning
    amount: float = Field(
        gt=0.0,
        lt=1.0,
        description="Fraction of prunable weights (l1_global, random) or filters (l2_filter) zeroed.",
    )


class CompressPTQOpConfig(_Block):
    quantization: CompressionQuantizationConfig = Field(default_factory=CompressionQuantizationConfig)
    precision: CompressionPrecisionConfig = Field(default_factory=CompressionPrecisionConfig)


class PruneOpConfig(_Block):
    pruning: CompressionPruningConfig


__all__ = [
    "ActivationCalibrator",
    "CompressPTQOpConfig",
    "CompressionPrecisionConfig",
    "CompressionPruningConfig",
    "CompressionQuantizationConfig",
    "PinnedDtypeName",
    "PruneOpConfig",
]
