"""Declarations for quantization, range tables and the precision pin (SPEC-LIFECYCLE-001 Q1/Q2/Q4).

Cost class: host-side declarations, no tensor work. Tensors (per-channel scales, histograms in
``ops``) never live in these models; only their identity and the rules do.
"""

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.compression import ActivationCalibrator, PinnedDtypeName

#: Histogram resolution of ``collect_ranges`` (SPEC-LIFECYCLE-001 Q1).
HIST_BINS = 2048


class PhysicsModuleQuantError(ValueError):
    """A quant rule, fake-quant or range row targets a module ``is_physics_module`` accepts."""


class NormalizationContractError(ValueError):
    """INT8 was requested without the I1 normalized-representation contract."""


class PinnedScopeQuantError(ValueError):
    """A QDQ node feeds a node inside a pinned (physics) scope."""


class PinnedPrecisionError(ValueError):
    """A pinned module produced a dtype other than the one declared."""


@dataclass(frozen=True)
class LayerQuantRule:
    """How one module type is quantized: weight scale axis, activation granularity."""

    weight_axis: int  # 0 = output channel (Conv, Linear); 1 for ConvTranspose
    act: Literal["per_tensor"] = "per_tensor"


@dataclass(frozen=True)
class RuleResolution:
    """What ``resolve_rules`` decided for every module of a model, nothing dropped silently."""

    rules: dict[str, LayerQuantRule] = field(default_factory=dict)
    unquantized: dict[str, str] = field(default_factory=dict)  # module name -> reason


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class QuantSpec(_Frozen):
    """The quantization decision of one checkpoint; its hash goes in ``manifest.export``."""

    method: Literal["int8_weight", "int8_static"]
    weight_bits: Literal[8] = 8
    layers: dict[str, LayerQuantRule]
    unquantized: dict[str, str]
    pinned_scopes: tuple[str, ...] = ()
    pinned_dtype: PinnedDtypeName = "fp32"
    normalization_hash: str | None = None
    calibration_manifest_sha: str | None = None


class PinnedPolicy(_Frozen):
    """Which scopes stay in which dtype; ``scopes`` come from ``pinned_modules`` only."""

    dtype: PinnedDtypeName = "fp32"
    scopes: tuple[str, ...] = ()


class RangeRow(_Frozen):
    """Calibrated range of one quantized layer's input activation."""

    amax: float
    scale: float
    percentile: float  # 100.0 for the max calibrator
    clipped_fraction: float = Field(ge=0.0, le=1.0)
    histogram: tuple[int, ...] = Field(min_length=HIST_BINS, max_length=HIST_BINS)
    bin_edges: tuple[float, float]


class RangeTable(_Frozen):
    """Schema of ``quant_ranges.json``: one row per quantized layer."""

    schema_version: Literal[1] = 1
    calibrator: ActivationCalibrator
    batches_used: int = Field(ge=1)
    normalization_hash: str | None = None
    calibration_manifest_sha: str | None = None
    rows: dict[str, RangeRow]
