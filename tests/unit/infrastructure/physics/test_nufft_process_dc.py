"""NUFFT sample-domain DC on an off-grid process (CPU, 64x64, synthetic, no generator)."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.data.normalization.kspace_log import compress_kspace_log
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.nufft_ops import NUFFTForwardModel
from spectramr.infrastructure.physics.nufft_process_dc import (
    NUFFTSampleDataConsistency,
    rung_of_sample_mask,
)
from spectramr.models.diffusion.noncartesian_spoke_process import NonCartesianSpokeProcess

IM = (64, 64)
LADDER = [1.0, 2.0, 4.0, 8.0]


def _process(log_scaled: bool = False) -> NonCartesianSpokeProcess:
    return NonCartesianSpokeProcess(
        num_spokes=64,
        samples_per_spoke=64,
        im_size=IM,
        num_timesteps=len(LADDER),
        max_acceleration=8.0,
        schedule_kwargs={"acceleration_range": list(LADDER)},
        kspace_log_scaled=log_scaled,
    )


@pytest.fixture(scope="module")
def process() -> NonCartesianSpokeProcess:
    return _process()


def _phantom(coils: int = 2) -> torch.Tensor:
    """Smooth complex disc images, one per coil, as centred k-space ``[1, C, H, W]``."""
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, IM[0]), torch.linspace(-1, 1, IM[1]), indexing="ij"
    )
    disc = torch.nn.functional.avg_pool2d(((xx**2 + yy**2) < 0.5).float()[None, None], 5, 1, 2)[
        0, 0
    ]
    images = [disc * (1 + 0.3 * c * xx) * torch.exp(1j * (0.5 + c) * yy) for c in range(coils)]
    return fft2c(torch.stack(images)[None].to(torch.complex64))


def _sample_residual(process, kspace: torch.Tensor) -> float:
    """``||m (A x - y)|| / ||m y||`` against the published measurement."""
    meas = process.last_sample_measurement
    predicted = process.nufft.forward_project(ifft2c(kspace), process.trajectory)
    mask = meas.mask.unsqueeze(1)
    return float((mask * (predicted - meas.samples)).norm() / (mask * meas.samples).norm())


def test_nufft_is_adjoint_to_its_adjoint() -> None:
    op = NUFFTForwardModel(im_size=IM)
    traj = torch.rand(2, 3000) * 2 * torch.pi - torch.pi
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1, 2, *IM, dtype=torch.complex64, generator=gen)
    y = torch.randn(1, 2, 3000, dtype=torch.complex64, generator=gen)
    lhs = (op.forward_project(x, traj).conj() * y).sum()
    rhs = (x.conj() * op.adjoint_project(y, traj)).sum()
    assert abs(lhs - rhs) / abs(lhs) < 1e-5


def test_hard_replacement_pins_the_retained_samples(process) -> None:
    """The CG projection closes the sample residual; one adjoint pass leaves ~11% of it.

    Equality to 1e-5 is not reached at any affordable iteration count: the masked
    sample Gram is ill-conditioned (measured 64x64: 2.5e-2 at 4 steps, 3.1e-3 at 12).
    """
    truth = _phantom()
    measured, _ = process.q_sample(truth, torch.tensor([2]))
    start = measured * 0.3
    before = _sample_residual(process, start)
    after = _sample_residual(
        process, NUFFTSampleDataConsistency(process, iterations=12)(start, measured, None)
    )
    one_pass = _sample_residual(
        process, NUFFTSampleDataConsistency(process, iterations=1)(start, measured, None)
    )
    assert after < 1e-2 < before
    assert after < one_pass / 10


def test_dc_is_idempotent_to_its_solver_tolerance(process) -> None:
    """A second call moves the output by a few percent of the first call's correction."""
    truth = _phantom()
    measured, _ = process.q_sample(truth, torch.tensor([2]))
    start = measured * 0.3
    layer = NUFFTSampleDataConsistency(process, iterations=12)
    once = layer(start, measured, None)
    twice = layer(once, measured, None)
    assert float((twice - once).norm() / (once - start).norm()) < 5e-2


def test_blend_moves_a_fraction_of_the_way(process) -> None:
    truth = _phantom()
    measured, _ = process.q_sample(truth, torch.tensor([2]))
    start = measured * 0.3
    full = NUFFTSampleDataConsistency(process, iterations=3)(start, measured, None)
    half = NUFFTSampleDataConsistency(process, blend=0.5, iterations=3)(start, measured, None)
    assert torch.allclose(half - start, 0.5 * (full - start), atol=1e-4 * float(full.abs().max()))


def test_interleaved_and_log_layouts_round_trip() -> None:
    proc = _process(log_scaled=True)
    truth = compress_kspace_log(as_interleaved(_phantom()), channel_dim=1)
    measured, _ = proc.q_sample(truth, torch.tensor([3]))
    out = NUFFTSampleDataConsistency(proc, iterations=2)(measured, measured, None)
    assert out.shape == measured.shape and out.dtype == measured.dtype
    assert torch.isfinite(out).all()


def test_rung_is_read_from_the_prefix_length(process) -> None:
    rows = process.sample_masks[torch.tensor([3, 0, 2])]
    assert rung_of_sample_mask(rows, process.sample_masks).tolist() == [3, 0, 2]


def test_refused_on_a_cartesian_process() -> None:
    class _Grid:
        degrades_off_grid = False

    with pytest.raises(ValueError, match="degrades on the grid"):
        NUFFTSampleDataConsistency(_Grid())


def test_refuses_a_call_with_no_published_measurement() -> None:
    proc = _process()
    with pytest.raises(ValueError, match="q_sample first"):
        NUFFTSampleDataConsistency(proc)(_phantom(), _phantom(), None)


def test_refuses_a_measurement_from_another_batch(process) -> None:
    process.q_sample(_phantom(), torch.tensor([1]))
    other = torch.cat([_phantom(), _phantom()])
    with pytest.raises(ValueError, match="another batch"):
        NUFFTSampleDataConsistency(process)(other, other, None)


def test_blend_outside_the_unit_interval_raises(process) -> None:
    with pytest.raises(ValueError, match="blend"):
        NUFFTSampleDataConsistency(process, blend=1.5)


def test_adds_no_state_dict_keys(process) -> None:
    assert NUFFTSampleDataConsistency(process).state_dict() == {}
