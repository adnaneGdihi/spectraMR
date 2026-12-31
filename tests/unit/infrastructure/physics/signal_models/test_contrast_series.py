"""The signal formulas against values worked out by hand."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.infrastructure.physics.signal_models.contrast_series import (
    pcasl_difference,
    prf_phase,
    z_spectrum,
)


def test_a_label_that_has_not_arrived_gives_no_difference() -> None:
    given = {"m0": 1000.0, "tau": 1.0, "t1_blood": 1.65}
    assert pcasl_difference(60.0, 2.0, delay=0.5, **given) == 0
    assert pcasl_difference(60.0, 1.4, delay=0.5, **given) > 0
    # At delay == att the two branches meet.
    before, after = (pcasl_difference(60.0, 1.0, delay=d, **given) for d in (1 - 1e-9, 1.0))
    assert before == pytest.approx(after, rel=1e-6)


def test_arrived_label_is_the_consensus_difference() -> None:
    """With one T1 and no transit time Buxton's model is the single-delay equation."""
    tissue_flow = pytest.importorskip("spectramr_io.tissue_flow", reason="NOT TESTED: no library")
    got = pcasl_difference(60.0, 0.0, 1.0, 1.8, 1.8, 1.65, t1_label=1.65)
    assert got == pytest.approx(tissue_flow.asl_difference(60.0, 3.0, 1.8, 1.8), rel=1e-12)


def test_a_pool_takes_its_depth_at_its_centre_and_half_at_half_width() -> None:
    depth = np.full((2, 2), 0.2)
    got = z_spectrum(100.0, [3.5, 4.5], (3.5, depth, 2.0))
    np.testing.assert_allclose(got[:, 0, 0], [80.0, 90.0])


def test_ten_degrees_at_three_tesla() -> None:
    # 127.7 Hz per ppm, 0.1 ppm, 10 ms.
    assert prf_phase(10.0, te=10.0, b0=3.0) == pytest.approx(-2 * np.pi * 0.12773, rel=1e-4)
