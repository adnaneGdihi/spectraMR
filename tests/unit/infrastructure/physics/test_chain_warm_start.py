"""Warm-start inversion of a declared severity lives in ``chain_warm_start``."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.physics.chain_warm_start import (
    acquisition_warm_start,
    warm_start_theta,
)
from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY


def test_warm_start_inverts_the_declared_endpoints_and_clamps():
    primary = DEGRADATION_REGISTRY["complex_gaussian"].severity.primary
    assert warm_start_theta("complex_gaussian", primary.at_theta_min) == pytest.approx(0.0)
    assert warm_start_theta("complex_gaussian", primary.at_theta_max) == pytest.approx(1.0)
    beyond = primary.at_theta_max + (primary.at_theta_max - primary.at_theta_min)
    assert warm_start_theta("complex_gaussian", beyond) == 1.0


def test_unknown_parameter_name_raises():
    with pytest.raises(KeyError, match="not a declared parameter"):
        warm_start_theta("complex_gaussian", 1.0, param="nope")


def test_acquisition_warm_start_only_moves_the_snr_axis():
    out = acquisition_warm_start(["complex_gaussian"], snr_delta_db=-10.0, default=0.25)
    assert 0.0 < out[0] < 1.0
    assert out[0] != 0.25
