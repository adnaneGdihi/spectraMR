"""spin_history: through-plane motion carries each source slice's magnetisation history."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from spectramr.infrastructure.physics.degradations import (
    AcquisitionGeometry,
    AcquisitionMode,
    apply_degradation,
)
from spectramr.infrastructure.physics.scanner_presets import FASTMRI_3T

from .invariants import GEOMETRIES, assert_axis_invariants

NAME = "spin_history"
M = AcquisitionMode
TR, T1, FA = 0.05, 1.0, 30.0
MS = AcquisitionGeometry(mode=M.MULTISLICE_2D, voxel_mm=(5.0, 1.0, 1.0))



@pytest.mark.parametrize("geom", ["ms_interleaved", "ms_sequential", "volume", "volume_centric"])
def test_invariants(geom):
    assert_axis_invariants(NAME, GEOMETRIES[geom])


@pytest.mark.parametrize("mode", [M.MULTISLICE_2D, M.VOLUME_3D])
def test_the_effect_starts_continuously_from_zero(mode):
    geom = replace(MS, mode=mode)
    x = torch.randn(1, 1, 6, 16, 16, dtype=torch.complex64)
    full = (apply_degradation(NAME, x, 1.0, seed=2, geometry=geom) - x).abs().mean()
    tiny = (apply_degradation(NAME, x, 1e-4, seed=2, geometry=geom) - x).abs().mean()
    assert 0 <= float(tiny) < 1e-3 * float(full)


def test_declared_peak_displacement_bounds_the_effect():
    # theta = 0.2 moves at most 1 mm = 0.2 pitch: slices far from the stack edge still hold
    # mostly their own content.
    x = torch.zeros(1, 1, 9, 16, 16, dtype=torch.complex64)
    x[:, :, 4] = 1.0
    out = apply_degradation(NAME, x, 0.2, seed=2, geometry=MS)
    assert float(out[0, 0, 4].abs().mean()) > 0.5
    assert float(out[0, 0, 7].abs().max()) < 1e-6 and float(out[0, 0, 1].abs().max()) < 1e-6


def test_profile_tr_and_flip_angle_are_forwarded():
    x = torch.randn(1, 1, 6, 8, 8, dtype=torch.complex64)
    prof = replace(FASTMRI_3T, geometry=MS, tr_ms=20.0, fa_deg=10.0)
    by_profile = apply_degradation(NAME, x, 0.8, seed=1, profile=prof)
    torch.testing.assert_close(
        by_profile, apply_degradation(NAME, x, 0.8, seed=1, geometry=MS, tr_ms=20.0, fa_deg=10.0)
    )
    other = apply_degradation(NAME, x, 0.8, seed=1, geometry=MS)
    assert not torch.allclose(by_profile, other)
    with pytest.raises(ValueError, match="fa_deg"):
        apply_degradation(NAME, x, 0.8, profile=prof, fa_deg=20.0)


@pytest.mark.parametrize(
    "kw", [{"fa_deg": 0.0}, {"fa_deg": 200.0}, {"tr_ms": -1.0}, {"t1_ms": 0.0}]
)
def test_bad_sequence_values_raise(kw):
    x = torch.ones(1, 1, 4, 8, 8, dtype=torch.complex64)
    with pytest.raises(ValueError, match=r"fa_deg|tr_ms|t1_ms"):
        apply_degradation(NAME, x, 0.5, geometry=MS, **kw)


def test_an_unknown_voxel_size_means_1_mm_voxels():
    x = torch.randn(1, 1, 4, 8, 8, dtype=torch.complex64)
    unknown = AcquisitionGeometry(mode=M.MULTISLICE_2D, voxel_mm=None)
    unit = AcquisitionGeometry(mode=M.MULTISLICE_2D, voxel_mm=(1.0, 1.0, 1.0))
    torch.testing.assert_close(
        apply_degradation(NAME, x, 0.5, seed=1, geometry=unknown),
        apply_degradation(NAME, x, 0.5, seed=1, geometry=unit),
    )
