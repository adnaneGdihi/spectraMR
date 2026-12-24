"""The nine motion-family registry axes run only on spectramr_io: domains, refusals, draws.

Before the torch bodies were deleted (``test_motion_characterization.py`` at 8794c5d0b7), drift and
sudden motion matched them to 1e-6 of the largest value, real and complex, and the seven
stochastic axes matched in 16-seed moments.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.catalogue.flow import flow_voids_2d
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
    SliceOrder,
)
from spectramr.infrastructure.physics.degradations.native_call import declared_native_axes
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError

AXES = (
    "rigid_motion", "pulsatile_motion", "translation_drift", "sudden_motion", "random_motion",
    "respiratory_motion", "local_intermittent_motion", "flow_ghosts", "flow_voids",
)  # fmt: skip
SEEDED = tuple(a for a in AXES if a not in ("translation_drift", "sudden_motion"))
SHORT_CIRCUIT = ("pulsatile_motion", "translation_drift", "sudden_motion", "random_motion")


def _x(shape=(2, 3, 32, 24)) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, dtype=torch.complex64) + 2.0


def _run(axis, x, theta=0.7, seed=3, **kw):
    return apply_degradation(axis, x, theta, seed=seed, **kw)


def test_the_nine_axes_are_tagged():
    assert set(AXES) <= declared_native_axes()


@pytest.mark.parametrize("axis", AXES)
def test_float64_is_refused_naming_the_axis(axis):
    with pytest.raises(UnsupportedDegradationError, match=axis):
        _run(axis, _x().to(torch.complex128))


@pytest.mark.parametrize("axis", AXES)
def test_a_tensor_that_requires_grad_is_refused(axis):
    with pytest.raises(RuntimeError):
        _run(axis, _x().requires_grad_())


@pytest.mark.parametrize("axis", AXES)
def test_the_output_domain_follows_the_retired_kernel(axis):
    real = _x().real.contiguous()
    out_real, out_cplx = _run(axis, real), _run(axis, _x())
    assert out_cplx.dtype == torch.complex64
    if axis == "flow_voids":  # keeps a real input real, signed
        assert out_real.dtype == torch.float32
        assert torch.allclose(out_real, _run(axis, real.to(torch.complex64)).real)
    else:
        assert out_real.dtype == torch.complex64


@pytest.mark.parametrize("axis", AXES)
def test_the_same_seed_gives_the_same_draw(axis):
    assert torch.equal(_run(axis, _x()), _run(axis, _x()))


@pytest.mark.parametrize("axis", SEEDED)
def test_another_seed_gives_another_draw(axis):
    assert not torch.equal(_run(axis, _x(), seed=1), _run(axis, _x(), seed=2))


@pytest.mark.parametrize("axis", ["translation_drift", "sudden_motion"])
def test_the_closed_form_axes_ignore_the_seed(axis):
    assert torch.equal(_run(axis, _x(), seed=1), _run(axis, _x(), seed=2))


@pytest.mark.parametrize("axis", SHORT_CIRCUIT)
def test_theta_zero_returns_the_input_without_a_native_call(axis, monkeypatch):
    from spectramr.infrastructure.physics.degradations import native_call

    monkeypatch.setattr(native_call, "degrade_axis", lambda *a, **k: pytest.fail("native call"))
    x = _x()
    assert _run(axis, x, theta=0.0) is x
    out = _run(axis, x.real.contiguous(), theta=0.0)
    assert out.is_complex() and torch.equal(out.real, x.real)


@pytest.mark.parametrize("axis", AXES)
def test_every_axis_is_the_identity_at_theta_zero(axis):
    x = _x()
    assert torch.equal(_run(axis, x, theta=0.0), x)


def test_rigid_motion_names_its_options():
    x = _x()
    assert not torch.equal(_run("rigid_motion", x), _run("rigid_motion", x, max_rotation=0.3))
    assert torch.equal(
        _run("rigid_motion", x, max_translation=7.0, max_rotation=0.07),
        _run("rigid_motion", x, max_translation=7.0, max_rotation=0.07),
    )
    with pytest.raises(TypeError):
        _run("rigid_motion", x, max_rotaton=0.3)
    with pytest.raises(ValueError, match="max_translation"):
        _run("rigid_motion", x, max_translation=1.0, max_translation_px=5.0)


@pytest.mark.parametrize("axis", ["respiratory_motion", "local_intermittent_motion"])
def test_a_misspelt_catalogue_option_raises(axis):
    with pytest.raises(TypeError, match="peak_mmm"):
        _run(axis, _x(), peak_mmm=3.0)


@pytest.mark.parametrize("axis", ["respiratory_motion", "local_intermittent_motion", "flow_voids"])
def test_the_voxel_size_is_read(axis):
    x = _x()

    def run(vox):
        geometry = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=vox)
        return _run(axis, x, geometry=geometry)

    a = run((3.0, 1.0, 1.0))
    assert torch.equal(a, run((3.0, 1.0, 1.0)))
    assert not torch.equal(a, run((6.0, 2.0, 2.0)))


@pytest.mark.parametrize("axis", ["rigid_motion", "pulsatile_motion", "flow_ghosts"])
def test_a_kernel_that_reads_no_voxel_size_refuses_one(axis):
    from spectramr.infrastructure.physics.degradations.native_call import call_native

    with pytest.raises(ValueError, match="voxel"):
        call_native(axis, _x(), 0.5, 0, voxel_mm=(1.0, 1.0, 1.0))


def test_flow_voids_scales_the_vessel_by_the_washout_factor():
    x = _x()
    vessel = torch.ones(2, 1, 32, 24)
    # v = 50 cm/s, TE 20 ms, thickness 10 mm: 1 - 0.5 mm/ms * 10 ms / 10 mm = 0.5.
    out = flow_voids_2d(x.real.contiguous(), 1.0, 0, voxel_mm=(10.0, 1.0, 1.0), vessel_map=vessel)
    assert torch.allclose(out, 0.5 * x.real, atol=1e-6)


def test_flow_ghosts_leaves_the_background_alone():
    x = _x()
    vessel = torch.zeros(2, 1, 32, 24)
    vessel[..., 10:14, 8:12] = 1.0
    out = _run("flow_ghosts", x, 1.0, vessel_map=vessel)
    assert not torch.equal(out, x)
    assert float((out - x).abs().max()) < 3.0 * float(x.abs().max())


@pytest.mark.parametrize("axis", ["random_motion", "translation_drift", "sudden_motion"])
def test_interleaved_slices_share_one_draw(axis):
    """The interleaved multislice fold puts every slice in one native call: one d(ky) for all."""
    s = _x((1, 2, 1, 32, 24))
    v = s.expand(1, 2, 4, 32, 24).contiguous()
    geometry = AcquisitionGeometry(
        mode=AcquisitionMode.MULTISLICE_2D, voxel_mm=None, slice_order=SliceOrder.INTERLEAVED
    )
    out = _run(axis, v, geometry=geometry)
    assert torch.equal(out[:, :, 0], out[:, :, 3])
    assert torch.allclose(out[:, :, 0], _run(axis, s[:, :, 0]), atol=1e-6)


def test_local_intermittent_motion_is_local_and_moves_only_block_lines():
    from spectramr.infrastructure.physics.fft_ops import fft2c

    x = _x((1, 1, 64, 64))
    out = _run("local_intermittent_motion", x, 1.0, max_block_fraction=1.0)
    changed = (out - x).abs() > 1e-5
    assert 0.0 < float(changed.float().mean()) < 0.5  # a compact region, not the whole image
    out = _run("local_intermittent_motion", x, 1.0, max_block_fraction=0.3)
    moved = ((fft2c(out) - fft2c(x)).abs() > 1e-5).any(-1).sum()
    assert 0 < int(moved) <= round(0.3 * 64)
