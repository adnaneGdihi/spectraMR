"""Tests for the GeoMamba-ULF unwarp schema: the readout shift model needs a declared bandwidth."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.geomamba_ulf import UnwarpConfig

REPO = Path(__file__).resolve().parents[5]


def test_readout_shift_without_a_bandwidth_is_refused_and_names_the_reader() -> None:
    with pytest.raises(ValidationError, match="ulf_pixel_bandwidth"):
        UnwarpConfig(enable_maxwell=True, shift_mode="readout")
    assert (REPO / "scripts/diagnostics/ulf_pixel_bandwidth.py").is_file() or not (
        REPO / "scripts/diagnostics"
    ).is_dir()


def test_readout_shift_with_a_bandwidth_loads() -> None:
    cfg = UnwarpConfig(enable_maxwell=True, shift_mode="readout", pixel_bandwidth_hz=120.0)
    assert cfg.pixel_bandwidth_hz == 120.0
