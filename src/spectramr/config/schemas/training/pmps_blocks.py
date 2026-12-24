"""Typed ``training.<block>`` configs of the PMPS strategies (Stages B, C, D).

Each class holds only its strategy's own knobs; the shared ``training:`` fields live on
``TrainingStrategyConfigSchema``. A typo under a block fails at load.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .pmps import (
    DataEfficiencySettingConfig,
    HFCorruptionConfig,
    MMDConfig,
    ProtocolSamplingConfig,
    SynthesisCorruptionConfig,
    SynthesisTissuePriorConfig,
    ULFCorruptionConfig,
)


class CorruptionCalibrationConfig(BaseModel):
    """``training.corruption_calibration`` (Stage B); the strategy still refuses to run."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    ulf_corruption: ULFCorruptionConfig = Field(default_factory=ULFCorruptionConfig)
    hf_corruption: HFCorruptionConfig = Field(default_factory=HFCorruptionConfig)
    mmd: MMDConfig = Field(default_factory=MMDConfig)
    calibration_iters: int = Field(default=5000, ge=1)


class PairedSynthesisConfig(BaseModel):
    """``training.paired_synthesis`` (Stage C): the frozen-model synthesis pass."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    n_synthetic_pairs: int = Field(default=10_000, ge=1)
    protocol_sampling: ProtocolSamplingConfig = Field(default_factory=ProtocolSamplingConfig)
    output_format: Literal["nifti", "h5", "npz"] = Field(default="nifti")
    output_root: Path
    defensibility_threshold: float = Field(default=1.5, ge=1.0, le=5.0)
    write_rejected: bool = Field(default=True)
    parallel_shards: int = Field(default=8, ge=1)
    tissue_prior: SynthesisTissuePriorConfig
    corruption: SynthesisCorruptionConfig


class DataEfficiencyHarnessConfig(BaseModel):
    """``training.data_efficiency_harness`` (Stage D); the strategy still refuses to run."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    downstream_translator_model: str = Field(
        default="enhanced_unet", description="Registry name of the translator trained per cell."
    )
    downstream_translator_kwargs: dict[str, Any] = Field(default_factory=dict)
    real_paired_manifest: Path
    synthetic_paired_manifest: Path | None = Field(
        default=None, description="Required only when a cell has n_synthetic > 0."
    )
    settings: list[DataEfficiencySettingConfig] = Field(default_factory=list)
    n_seeds_per_setting: int = Field(default=5, ge=1)
    loso_n_folds: int = Field(default=10, ge=1)
    primary_metric: Literal["lpips", "ssim", "psnr"] = Field(default="lpips")
    secondary_metrics: list[str] = Field(default_factory=lambda: ["ssim", "psnr", "haarpsi"])
    bootstrap_n_resamples: int = Field(default=1000, ge=1)
    multiple_comparison_correction: Literal["holm_sidak", "bonferroni", "fdr_bh"] = Field(
        default="holm_sidak"
    )

    @field_validator("settings")
    @classmethod
    def _at_least_one_setting(
        cls, v: list[DataEfficiencySettingConfig]
    ) -> list[DataEfficiencySettingConfig]:
        if not v:
            raise ValueError("data_efficiency_harness.settings must contain at least one cell.")
        return v

    @model_validator(mode="after")
    def _synthetic_manifest_when_used(self) -> DataEfficiencyHarnessConfig:
        needs = [s.name for s in self.settings if s.n_synthetic > 0]
        if needs and self.synthetic_paired_manifest is None:
            raise ValueError(
                "data_efficiency_harness.synthetic_paired_manifest is unset, but cells "
                f"{needs} declare n_synthetic > 0."
            )
        return self


__all__ = [
    "CorruptionCalibrationConfig",
    "DataEfficiencyHarnessConfig",
    "PairedSynthesisConfig",
]
