"""A run of one scanner and one spin echo of a brain, for the options of a scanner. SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

SE = {"tr_ms": 500, "te_ms": 15}


def one_scanner_config(scanner: dict[str, Any], **twin: Any) -> ScannerTwinConfigSchema:
    """``scanner`` over a preset without errors, and ``twin`` over the rest of the run."""
    row = {"snr0": {"brain": 9}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1.0, 1.0)}
    base = {
        "matrix": 32, "n_coils": 2, "patients": ["brain/healthy"], "protocols": {"p": SE},
        "protocol_of": {"brain": ["p"]}, "scanners": {"a": row | scanner},
    }  # fmt: skip
    return ScannerTwinConfigSchema.model_validate(base | twin)
