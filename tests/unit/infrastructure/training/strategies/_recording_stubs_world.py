"""A tiny scan world model and the parts of a session batch that only it reads."""

from __future__ import annotations

from spectramr.core.scan_faults import FAULT_NAMES, MOTION_STEPS
from spectramr.models.generators.scan_world_model import ScanWorldModel

from ._recording_stubs_arms import CONTRASTS
from ._strategy_recording_stubs import FIELDS, REAL, SIZE, B, _rand

_FAULTS = (B, CONTRASTS, len(FAULT_NAMES))

REAL.update(
    scan_world=lambda m: ScanWorldModel(m["in_channels"], m["out_channels"], **m["model_kwargs"])
)
FIELDS.update(
    t1_ms=lambda c: 500.0 + 1500.0 * _rand(B, 1, SIZE, SIZE, seed=31),
    t2_ms=lambda c: 40.0 + 110.0 * _rand(B, 1, SIZE, SIZE, seed=32),
    error_b0_hz=lambda c: 30.0 * _rand(B, 1, SIZE, SIZE, seed=33),
    error_b1=lambda c: 0.9 + 0.2 * _rand(B, 1, SIZE, SIZE, seed=34),
    fault_strength=lambda c: _rand(*_FAULTS, seed=35).round(),
    fault_known=lambda c: _rand(*_FAULTS, seed=36).round(),
    motion_path=lambda c: _rand(B, CONTRASTS, 6, MOTION_STEPS, seed=37),
)
