"""Unit tests for :mod:`spectramr.config.schemas.training.hardware_warp`.

The schema is the one owner of the calibration knobs' defaults and bounds, so the tests pin
what the Tier-1 check and the strategy will read: the defaults, every bound, the degree-band
validator and the strictness (frozen, unknown key raises).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.hardware_warp import HardwareWarpCalibrationConfig

pytestmark = [pytest.mark.unit]

REQUIRED = {
    "pose_set_path": "tests/fixtures/hardware_warp/pose_set_two_axes.json",
    "artifact_path": "experiments/results/hwc/artifact.pt",
    "unit_id": "hyperfine_swoop_lumc",
    "software_version": "unknown",
}


class TestDefaultsAndBounds:
    def test_defaults(self) -> None:
        cfg = HardwareWarpCalibrationConfig(**REQUIRED)
        assert (cfg.max_degree, cfg.min_degree) == (4, 2)
        assert cfg.ball_radius_mm == 100.0
        assert cfg.basis_points_per_axis == 9
        assert cfg.identifiability_floor == pytest.approx(1e-4)
        assert cfg.readout_term == "off"
        assert isinstance(cfg.pose_set_path, Path)
        assert isinstance(cfg.artifact_path, Path)

    @pytest.mark.parametrize("name", sorted(REQUIRED))
    def test_required_knobs_are_required(self, name: str) -> None:
        with pytest.raises(ValidationError, match=name):
            HardwareWarpCalibrationConfig(
                **{k: v for k, v in REQUIRED.items() if k != name}
            )

    @pytest.mark.parametrize(
        "override",
        [
            {"max_degree": 1},
            {"max_degree": 9},
            {"min_degree": 0},
            {"ball_radius_mm": 0.0},
            {"basis_points_per_axis": 4},
            {"basis_points_per_axis": 42},
            {"identifiability_floor": 0.0},
            {"readout_term": "within_session"},
            {"unit_id": ""},
            {"software_version": ""},
        ],
        ids=lambda o: "=".join(map(str, next(iter(o.items())))),
    )
    def test_out_of_range_values_raise(self, override: dict) -> None:
        with pytest.raises(ValidationError, match=next(iter(override))):
            HardwareWarpCalibrationConfig(**{**REQUIRED, **override})

    def test_min_degree_above_max_degree_raises(self) -> None:
        with pytest.raises(ValidationError, match=r"min_degree .* must not exceed max_degree"):
            HardwareWarpCalibrationConfig(**REQUIRED, min_degree=5, max_degree=4)

    def test_equal_degrees_are_a_single_block(self) -> None:
        cfg = HardwareWarpCalibrationConfig(**REQUIRED, min_degree=3, max_degree=3)
        assert cfg.min_degree == cfg.max_degree == 3


class TestStrictness:
    def test_unknown_key_raises(self) -> None:
        with pytest.raises(ValidationError, match="max_degre"):
            HardwareWarpCalibrationConfig(**REQUIRED, max_degre=3)

    def test_frozen(self) -> None:
        cfg = HardwareWarpCalibrationConfig(**REQUIRED)
        with pytest.raises(ValidationError):
            cfg.max_degree = 5  # type: ignore[misc]
