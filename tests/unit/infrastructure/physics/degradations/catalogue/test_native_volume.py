"""The volume-only axes resolve spectramr_io in every mode, keep the torch dtype contract, refuse.

Before the torch kernels were deleted, on CPU: through_plane_pve agreed to 1.5e-7 relative,
slice_crosstalk bitwise, off_resonance_slice_shift and inflow_enhancement bitwise given the field
or vessel map; the seeded draws (and spin_history) agreed in mean degradation energy within 2
standard errors at 400-2000 seeds.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.catalogue import native_volume
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degrade_seam import (
    VOLUME_ONLY_AXES,
    UnsupportedDegradationError,
)

_GEOMETRY = {
    AcquisitionMode.MULTISLICE_2D: AcquisitionGeometry(
        mode=AcquisitionMode.MULTISLICE_2D, voxel_mm=(5.0, 1.0, 1.0), slice_thickness_mm=4.0
    ),
    AcquisitionMode.VOLUME_3D: AcquisitionGeometry(
        mode=AcquisitionMode.VOLUME_3D, voxel_mm=(2.0, 1.0, 1.0)
    ),
}
_CASES = [
    (axis, mode)
    for axis in sorted(VOLUME_ONLY_AXES)
    for mode in DEGRADATION_REGISTRY[axis].implementations
]


def _x(dtype=torch.complex64) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.rand(1, 2, 6, 24, 20, generator=g) + 0.5
    return x.to(dtype) if not dtype.is_complex else (x * (1 + 0.3j)).to(dtype)


@pytest.mark.parametrize(("axis", "mode"), _CASES)
def test_every_mode_resolves_the_native_kernel_and_calls_the_seam(axis, mode, monkeypatch):
    assert DEGRADATION_REGISTRY[axis].implementations[mode].__module__ == native_volume.__name__
    seen = []
    real = native_volume.degrade_volume_axis
    monkeypatch.setattr(
        native_volume,
        "degrade_volume_axis",
        lambda name, x, *a, **k: seen.append((name, x.dim())) or real(name, x, *a, **k),
    )
    out = apply_degradation(axis, _x(), 0.8, seed=2, geometry=_GEOMETRY[mode])
    assert seen == [(axis, 5)]
    assert out.shape == (1, 2, 6, 24, 20) and torch.isfinite(out).all()


@pytest.mark.parametrize(("axis", "mode"), _CASES)
def test_a_real_volume_comes_back_complex_except_for_inflow(axis, mode):
    out = apply_degradation(axis, _x(torch.float32), 0.8, seed=2, geometry=_GEOMETRY[mode])
    want = torch.float32 if axis == "inflow_enhancement" else torch.complex64
    assert out.dtype == want


@pytest.mark.parametrize(
    "axis", ["off_resonance_slice_shift", "spin_history", "inflow_enhancement"]
)
def test_the_seeded_axes_are_reproducible_and_move_with_the_seed(axis):
    geometry = _GEOMETRY[AcquisitionMode.MULTISLICE_2D]
    a = apply_degradation(axis, _x(), 1.0, seed=4, geometry=geometry)
    assert torch.equal(a, apply_degradation(axis, _x(), 1.0, seed=4, geometry=geometry))
    assert not torch.equal(a, apply_degradation(axis, _x(), 1.0, seed=5, geometry=geometry))


@pytest.mark.parametrize("axis", sorted(VOLUME_ONLY_AXES))
def test_double_precision_grad_and_boolean_options_are_refused(axis):
    geometry = _GEOMETRY[AcquisitionMode.MULTISLICE_2D]
    with pytest.raises(UnsupportedDegradationError, match=axis):
        apply_degradation(axis, _x(torch.complex128), 0.5, seed=0, geometry=geometry)
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(axis, _x().requires_grad_(), 0.5, seed=0, geometry=geometry)
    if axis != "through_plane_pve":
        with pytest.raises(ValueError, match="positive number"):
            option = "bw_rf_hz" if axis == "off_resonance_slice_shift" else "tr_ms"
            apply_degradation(axis, _x(), 0.5, seed=0, geometry=geometry, **{option: True})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize(("axis", "mode"), _CASES)
def test_cuda_runs_on_the_device_without_a_host_sync(axis, mode):
    x = _x().cuda()
    apply_degradation(axis, x, 0.8, seed=2, geometry=_GEOMETRY[mode])  # warm-up: plan + NVRTC
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = apply_degradation(axis, x, 0.8, seed=2, geometry=_GEOMETRY[mode])
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert out.device == x.device and out.shape == x.shape
    cpu = apply_degradation(axis, x.cpu(), 0.8, seed=2, geometry=_GEOMETRY[mode])
    if axis in ("through_plane_pve", "slice_crosstalk"):
        torch.testing.assert_close(out.cpu(), cpu, rtol=1e-4, atol=1e-5)
