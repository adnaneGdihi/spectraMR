"""The ``QuantSpec`` of one compressed checkpoint, built once and hashed (SPEC-LIFECYCLE-001 Q1/Q4).

Cost class: host-side, once per run or load; one module walk and one JSON hash.
"""

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from torch import nn

from spectramr.models.quantization.precision_policy import pinned_modules
from spectramr.models.quantization.rules import resolve_rules
from spectramr.models.quantization.types import PinnedDtypeName, QuantSpec


def normalization_hash(record: Mapping[str, Any]) -> str:
    """Hash of ``manifest.data.normalization``; the INT8 ranges are only valid under that record."""
    return hashlib.sha256(
        json.dumps(dict(record), sort_keys=True, default=str).encode()
    ).hexdigest()


def quant_spec_hash(spec: QuantSpec) -> str:
    return hashlib.sha256(spec.model_dump_json().encode()).hexdigest()


def build_quant_spec(
    model: nn.Module,
    method: str,
    *,
    pinned_dtype: PinnedDtypeName = "fp32",
    normalization: str | None = None,
    calibration_sha: str | None = None,
) -> QuantSpec:
    """Rules of every quantizable layer of ``model``; physics modules are listed as unquantized."""
    resolution = resolve_rules(model)
    return QuantSpec(
        method=method,  # type: ignore[arg-type]  # validated by QuantSpec
        layers=resolution.rules,
        unquantized=resolution.unquantized,
        pinned_scopes=tuple(sorted(pinned_modules(model))),
        pinned_dtype=pinned_dtype,
        normalization_hash=normalization,
        calibration_manifest_sha=calibration_sha,
    )
