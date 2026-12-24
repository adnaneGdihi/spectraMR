"""Coil self-consistency projection (Algorithm E): what the loop hands ``spectramr_io`` and keeps."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from spectramr_io import solvers

import spectramr.models.diffusion.reverse_spirit as spirit
from spectramr.models.diffusion.reverse_domain import linear_kspace
from spectramr.models.diffusion.reverse_integrity import ReverseIntegrityError
from tests.unit.models.diffusion import _reverse_phantom as P

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def setting():
    proc = P.process(8.0)
    target = P.kspace()
    mask = P.mask(proc)
    return proc, target, target * mask, mask


def _sampler(proc, target, check="raise"):
    return P.sampler(
        P.Oracle(target, proc), "replace_freeze_dc", projection="spirit", integrity_check=check
    )


def _linear(x):
    return linear_kspace(x, log_scaled=False).to(torch.complex64)


def _error(x, target, free):
    return float((_linear(x - target).abs() * free).pow(2).sum().sqrt())


def test_the_projection_is_the_librarys_solve_around_the_estimate(setting) -> None:
    proc, target, meas, mask = setting
    estimate = meas + (1 - mask) * 0.5 * target.flip(-1)
    out = spirit.build_spirit(_sampler(proc, target), meas, mask)(estimate, mask, where="test")
    want = solvers.solve(
        "spirit",
        _linear(meas).contiguous(),
        mask=mask[:, 0].expand(-1, *meas.shape[-2:]).contiguous(),
        arrays={"prior": _linear(estimate).contiguous()},
        prior_weight=spirit.PRIOR_WEIGHT,
        window_h=spirit.KERNEL[0],
        window_w=spirit.KERNEL[1],
        max_iter=spirit.MAX_ITER,
    ).outputs["kspace"]
    assert torch.allclose(_linear(out), want, atol=1e-5 * float(want.abs().max()))


def test_a_corrupted_estimate_moves_toward_the_target_and_the_measured_bins_are_held(
    setting,
) -> None:
    proc, target, meas, mask = setting
    gen = torch.Generator().manual_seed(0)
    free = (mask == 0).float()
    scale = float((target * free).pow(2).mean().sqrt())
    estimate = target + free * scale * torch.randn(target.shape, generator=gen)
    out = spirit.build_spirit(_sampler(proc, target), meas, mask)(estimate, mask, where="test")
    assert _error(out, target, free) < 0.9 * _error(estimate, target, free)
    held = mask.bool().expand_as(out)
    assert torch.equal(out[held], estimate[held])


def test_the_estimate_is_read(setting) -> None:
    """PLANTED shape: a plain SPIRiT solve returns the same answer for every estimate."""
    proc, target, meas, mask = setting
    project = spirit.build_spirit(_sampler(proc, target), meas, mask)
    free = 1 - mask
    a, b = (project(meas + s * free * target, mask, where="test") for s in (1.0, -1.0))
    assert _error(a, b, free) > 0.5 * _error(target, 0 * target, free)


def test_training_passes_the_gradient_straight_through_the_correction(setting) -> None:
    proc, target, meas, mask = setting
    project = spirit.build_spirit(_sampler(proc, target), meas, mask, sync_checks=False)
    x = target.clone().requires_grad_()
    weight = torch.randn(x.shape, generator=torch.Generator().manual_seed(0))
    (project(x, mask, where="test") * weight).sum().backward()
    assert torch.allclose(x.grad, weight, atol=1e-5)


def test_a_failed_solve_raises(setting, monkeypatch) -> None:
    proc, target, meas, mask = setting

    def broken(name, y, **kw):
        return SimpleNamespace(outputs={"kspace": y}, status=lambda: ["converged", "nonfinite"])

    monkeypatch.setattr(spirit.solvers, "solve", broken)
    with pytest.raises(ReverseIntegrityError) as info:
        spirit.build_spirit(_sampler(proc, target), meas, mask)(meas, mask, where="test")
    assert info.value.invariant == "projection_residual"


def test_too_few_measured_rows_to_calibrate_is_refused(setting) -> None:
    proc, target, _, _ = setting
    mask = torch.zeros(target.shape[0], 1, *target.shape[-2:])
    mask[..., [20, 32, 44], :] = 1.0
    project = spirit.build_spirit(_sampler(proc, target), target * mask, mask)
    with pytest.raises(ValueError, match="centre block"):
        project(target * mask, mask, where="test")
