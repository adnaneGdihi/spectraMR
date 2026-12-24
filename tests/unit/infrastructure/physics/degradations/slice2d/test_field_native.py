"""The field axes run on spectramr_io: contract, determinism, closed forms and tensor inputs.

Against the retired torch kernels the deterministic axes agreed to float32 round-off (relative max
5.3e-7, fat-map chemical_shift_phase exactly) and the stochastic ones in the 200-seed distribution
of mean magnitude and severity (|z| <= 2.33), taken before the torch bodies were deleted.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from scripts.ci.degradation_golden_inputs import required_kwargs
from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.native_call import native_axis_of
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError

STOCHASTIC = (
    "b0",
    "b0_geometric_distortion",
    "bias",
    "susceptibility",
    "coil_miscal",
    "magic_angle",
    "chemical_shift_phase",
)
AXES = (*STOCHASTIC, "b0_drift", "gradient_delay", "field_contrast")
KEEP_REAL = ("chemical_shift_phase", "field_contrast")


def _x(shape=(2, 1, 32, 32)) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, dtype=torch.complex64)


def _needed(axis, x) -> dict[str, Any]:
    return required_kwargs(axis, x)


def _run(axis, x, theta, seed=1, **kw):
    return apply_degradation(axis, x, theta, seed=seed, **{**_needed(axis, x), **kw})


@pytest.mark.parametrize("axis", AXES)
def test_the_registry_resolves_the_tagged_kernel(axis):
    assert native_axis_of(DEGRADATION_REGISTRY[axis].fn) == axis


@pytest.mark.parametrize("axis", AXES)
def test_a_real_input_keeps_the_domain_the_torch_kernel_returned(axis):
    out = _run(axis, _x().real.contiguous(), 0.6)
    assert out.dtype == (torch.float32 if axis in KEEP_REAL else torch.complex64)


@pytest.mark.parametrize("axis", AXES)
def test_grad_and_double_precision_are_refused(axis):
    x = _x()
    kw = _needed(axis, x)
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(axis, x.clone().requires_grad_(), 0.6, **kw)
    with pytest.raises(UnsupportedDegradationError, match=axis):
        apply_degradation(axis, x.to(torch.complex128), 0.6, **kw)


@pytest.mark.parametrize("axis", STOCHASTIC)
def test_a_stochastic_axis_is_seeded_and_moves_with_the_seed(axis):
    x = _x()
    a = _run(axis, x, 0.8)
    assert torch.equal(a, _run(axis, x, 0.8))
    assert not torch.equal(a, _run(axis, x, 0.8, seed=2))


def test_gradient_delay_is_the_signed_ramp_per_line_parity():
    from spectramr.infrastructure.physics.fft_ops import fftnc, ifftnc

    x, theta = _x(), 0.8
    h, w = x.shape[-2:]
    sign = (torch.arange(h) % 2 * 2 - 1).float().view(-1, 1)
    pos = (torch.arange(w) - w // 2).float().view(1, -1)
    phase = torch.exp(-1j * math.pi * theta * 0.5 * sign * pos / w)
    want = ifftnc(fftnc(x, dims=(-2,)) * phase, dims=(-2,))
    torch.testing.assert_close(_run("gradient_delay", x, theta), want, rtol=0, atol=1e-5)


def test_a_fat_map_gives_the_two_species_magnitude():
    x = _x()
    fat = torch.full((2, 1, 32, 32), 0.5)
    out = _run("chemical_shift_phase", x, 1.0, fat_map=fat)
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=1e-6)


def test_magic_angle_reads_the_foreground_mask():
    x = _x()
    none = torch.zeros(2, 1, 32, 32)
    assert torch.equal(_run("magic_angle", x, 1.0, foreground_mask=none), x)


def test_bias_is_a_real_gain_within_the_declared_log_range():
    x = _x()
    gain = _run("bias", x, 1.0) / x
    assert float(gain.imag.abs().max()) < 1e-5
    assert float(gain.real.log().abs().max()) <= 1.2 + 1e-5


@pytest.mark.parametrize(
    ("axis", "bad"), [("susceptibility", {"b0_axis": "z"}), ("b0_drift", {"sequence": "tse"})]
)
def test_an_unknown_option_value_raises(axis, bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        _run(axis, _x(), 0.5, **bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("axis", AXES)
def test_cuda_runs_on_the_device_and_is_deterministic(axis):
    x = _x().cuda()
    kw = _needed(axis, _x())
    if "qmaps" in kw:
        kw["qmaps"] = {k: v.cuda() for k, v in kw["qmaps"].items()}
    out = apply_degradation(axis, x, 0.6, seed=3, **kw)
    assert out.device == x.device and out.shape == x.shape
    assert torch.equal(out, apply_degradation(axis, x, 0.6, seed=3, **kw))
