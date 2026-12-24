"""Reports of ``compress_ptq`` and ``prune_static``; no accuracy numbers, the evaluate stage owns those."""

from typing import Any

from pydantic import BaseModel, ConfigDict


class _Report(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LayerRange(_Report):
    layer: str
    amax: float
    scale: float
    percentile: float
    clipped_fraction: float


class QuantApplied(_Report):
    granularity_table: dict[str, str]
    quantized_layers: tuple[str, ...]
    unquantized_layers: dict[str, str]  # layer -> reason
    pinned_scopes: tuple[str, ...]


class QuantReport(_Report):
    declared: dict[str, Any]
    applied: QuantApplied
    per_layer: tuple[LayerRange, ...]
    model_size_mb_fp32: float
    model_size_mb: float
    calibration_manifest_sha: str
    calibration_batches_used: int


class PruneReport(_Report):
    declared: dict[str, Any]
    applied: dict[str, Any]
    weight_sparsity: float
    per_layer_sparsity: dict[str, float]
    skipped_physics: tuple[str, ...]
