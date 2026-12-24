"""Contract tests for the shared off-grid prefix base (CPU, synthetic, no model)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.diffusion.noncartesian_spoke_process import NonCartesianSpokeProcess
from spectramr.models.diffusion.offgrid_prefix_process import OffGridPrefixProcess

IM = (64, 64)
LADDER = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 16.0]
ARM = Path("experiments/inprogress/kspace_filling/nc_graph/experiment_43_nc_control_gridded.yaml")


@pytest.fixture(scope="module", autouse=True)
def _private_cache_root(tmp_path_factory):
    """Builds read and write a private build cache, never the user's."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path_factory.mktemp("offgrid_cache")))
        yield


def _process(**overrides) -> NonCartesianSpokeProcess:
    kwargs = {
        "num_spokes": 128,
        "samples_per_spoke": 128,
        "im_size": IM,
        "num_timesteps": len(LADDER),
        "max_acceleration": 16.0,
        "schedule_kwargs": {"acceleration_range": list(LADDER)},
    }
    kwargs.update(overrides)
    return NonCartesianSpokeProcess(**kwargs)


@pytest.fixture(scope="module")
def process() -> NonCartesianSpokeProcess:
    return _process()


def test_cascade_batch_masks_is_the_grid_coverage_of_each_rung(process) -> None:
    """The reverse loop's reveals must follow the trajectory, not the Cartesian cascade."""
    t = torch.arange(len(LADDER)).flip(0)
    masks = process.cascade_batch_masks(t, IM, torch.device("cpu"))
    assert masks.shape == (len(LADDER), 1, *IM)
    for row, rung in enumerate(t.tolist()):
        assert torch.equal(masks[row, 0], process.grid_coverage[rung])
    revealed = (masks[:-1] - masks[1:]).clamp(min=0).sum()
    assert revealed == 0, "a coarser rung covers a bin a finer one does not"


def test_cascade_batch_masks_refuses_another_matrix(process) -> None:
    with pytest.raises(ValueError, match="rebuild the process"):
        process.cascade_batch_masks(torch.tensor([0]), (32, 32), torch.device("cpu"))


def test_prefixes_and_coverage_are_nested(process) -> None:
    masks = process.sample_masks > 0
    assert not (masks[1:] & ~masks[:-1]).any()
    cover = process.grid_coverage > 0
    assert not (cover[1:] & ~cover[:-1]).any()
    assert process.nesting_leak_report() == []


@pytest.mark.parametrize("layout", ["complex", "interleaved", "log"])
def test_an_r1_rung_returns_x_start_exactly(layout: str) -> None:
    from spectramr.data.normalization.kspace_log import compress_kspace_log

    proc = _process(kspace_log_scaled=layout == "log")
    k = torch.randn(2, 2, *IM, dtype=torch.complex64)
    x = {"complex": k, "interleaved": as_interleaved(k), "log": compress_kspace_log(k)}[layout]
    x_t, _ = proc.q_sample(x, torch.tensor([0, len(LADDER) - 1]))
    assert torch.equal(x_t[0], x[0])
    assert not torch.allclose(x_t[1], x[1])


@pytest.mark.parametrize(("axis", "pe_row"), [(-1, 1), (-2, 0)])
def test_extent_keeps_every_sample_inside_the_phase_encode_band(axis: int, pe_row: int) -> None:
    extent = 0.6
    proc = _process(trajectory_extent=extent, phase_encode_axis=axis)
    traj = proc.trajectory
    assert traj[pe_row].abs().max() <= extent * math.pi + 1e-6
    assert traj[1 - pe_row].abs().max() == pytest.approx(math.pi, rel=1e-4)
    # The covered bins stay inside the band on the PE axis of the grid.
    n = IM[pe_row]
    half = math.ceil(extent * n / 2)
    covered = proc.grid_coverage[0].sum(dim=1 - pe_row).nonzero().flatten()
    assert covered.min() >= n // 2 - half and covered.max() <= n // 2 + half


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"trajectory_extent": 0.0}, r"must lie in \(0, 1\]"),
        ({"trajectory_extent": 1.5}, r"must lie in \(0, 1\]"),
        ({"trajectory_extent": 0.5}, "phase_encode_axis"),
    ],
)
def test_unusable_extents_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _process(**kwargs)


class _OnePoint(OffGridPrefixProcess):
    """One sample at +pi/2 on trajectory row 0, to pin the coverage orientation."""

    total_units = 2
    samples_per_unit = 1

    def _build_trajectory(self):
        return torch.tensor([[math.pi / 2, 0.0], [0.0, 0.0]])

    def _build_dcf(self, traj, sample_masks):
        return torch.ones(sample_masks.shape)

    def _prefix_budget(self):
        return torch.tensor([2, 1])


def test_coverage_marks_the_bin_the_nufft_grids_to() -> None:
    """Row 0 of the trajectory is the H axis; a transposed coverage reveals the wrong bins."""
    proc = _OnePoint(
        im_size=(32, 32),
        num_timesteps=2,
        max_acceleration=2.0,
        schedule_kwargs={"acceleration_range": [1.0, 2.0]},
    )
    y = torch.tensor([[[1.0 + 0j]]], dtype=torch.complex64)
    image = proc.nufft.adjoint_project(y, proc.trajectory[:, :1])
    peak = divmod(int(fft2c(image).abs()[0, 0].argmax()), 32)
    assert peak == (24, 16)
    assert proc.grid_coverage[1, 24, 16] == 1 and proc.grid_coverage[1].sum() == 1


def test_the_nc_graph_arm_still_loads_its_process(monkeypatch) -> None:
    """Routed to the spoke process; the 256x256 build itself takes minutes on CPU, so it is captured."""
    from spectramr.infrastructure.validation.witness.checks import schedule_certification_common
    from spectramr.models.diffusion import forward_process_registry as reg

    monkeypatch.setattr(reg, "build_forward_process", lambda name, **kw: name)
    schedule_certification_common._PROCESS_MEMO.clear()
    doc = yaml.safe_load(ARM.read_text())
    try:
        built = schedule_certification_common.build_process_from_config(doc)
    finally:
        schedule_certification_common._PROCESS_MEMO.clear()
    assert built == "golden_angle_spokes"


def test_mask_at_is_the_grid_coverage_so_ladder_audits_read_the_trajectory(process) -> None:
    for t in range(len(LADDER)):
        assert torch.equal(process.mask_at(t, IM), process.grid_coverage[t] > 0)
    with pytest.raises(ValueError, match="trajectory's"):
        process.mask_at(0, (32, 32))


def test_removed_energy_is_counted_over_uncovered_bins(process) -> None:
    prior = torch.ones(1, 1, *IM, dtype=torch.complex64)
    stats = process.removed_line_energy_stats(IM, prior, domain="kspace")
    cover = process.grid_coverage > 0
    expected = [int((cover[t - 1] & ~cover[t]).sum()) for t in range(1, len(LADDER))]
    assert [s["bins_removed"] for s in stats] == expected


def _ellipse_kspace() -> torch.Tensor:
    """A sharp-edged phantom with a phase ramp, ``[H, W]`` k-space."""
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, IM[0]), torch.linspace(-1, 1, IM[1]), indexing="ij"
    )
    image = ((xx / 0.7) ** 2 + (yy / 0.9) ** 2 < 1).float() + 0.6 * ((xx - 0.2) ** 2 + yy**2 < 0.05)
    return fft2c((image * torch.exp(0.5j * xx))[None, None].to(torch.complex64))[0, 0]


def test_covered_bins_match_the_truth_at_every_rung(process) -> None:
    """The least-squares ``x_t`` is an unscaled estimate of the truth on the bins its rung covers.

    Measured as ``sum_cov conj(X) x_t / sum_cov |X|^2``. A projection over the whole grid
    counts the uncovered bins too and falls with R by design; that is the energy the model
    fills, not a scale error. At 256x256, R 2-16, four held-out probes: worst 0.15% radial,
    1.45% spiral under the on-sample/Nyquist coverage (1.4% and 10.8% under nearest-bin).
    """
    truth = _ellipse_kspace()
    rungs = torch.arange(len(LADDER))
    x_t, coverage = process.q_sample(truth.expand(len(LADDER), 1, *IM).clone(), rungs)
    cov = coverage[:, 0]
    ratio = (cov * truth.conj() * x_t[:, 0]).sum((-2, -1)) / (cov * truth.abs() ** 2).sum((-2, -1))
    assert (ratio - 1).abs().max() < 0.01, (ratio - 1).abs().tolist()


@pytest.mark.parametrize("builder", ["spoke", "spiral"])
def test_x_t_reproduces_the_retained_samples(builder: str) -> None:
    """``A_m x_t`` matches the rung's samples to the residual a fixed step count reaches.

    White k-space is the slowest case; measured at 32 steps: 0.8% spoke, 1.3% spiral.
    """
    from spectramr.models.diffusion.noncartesian_spiral_process import NonCartesianSpiralProcess

    common = {
        "im_size": (32, 32),
        "num_timesteps": 3,
        "max_acceleration": 4.0,
        "schedule_kwargs": {"acceleration_range": [1.0, 2.0, 4.0]},
        "least_squares_iterations": 32,
    }
    if builder == "spoke":
        proc = NonCartesianSpokeProcess(num_spokes=64, samples_per_spoke=64, **common)
        bound = 0.015
    else:
        proc = NonCartesianSpiralProcess(num_interleaves=8, **common)
        bound = 0.02
    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(2, 2, 32, 32, dtype=torch.complex64, generator=gen)
    rungs = torch.tensor([1, 2])
    x_t, _ = proc.q_sample(x0, rungs)
    y = proc.last_sample_measurement.samples
    mask = proc.sample_masks[rungs].unsqueeze(1)
    residual = (proc.nufft.forward_project(ifft2c(x_t), proc.trajectory) - y) * mask
    rel = residual.norm(dim=-1) / (y * mask).norm(dim=-1)
    assert rel.max() < bound, rel.tolist()


def test_x_t_is_the_shared_cg_solve_from_zero(process) -> None:
    """One CG owner (non-negotiable 17): ``q_sample`` is ``sample_projection`` from zero."""
    from spectramr.infrastructure.physics.nufft_data_consistency import sample_projection

    x0 = torch.randn(2, 2, *IM, dtype=torch.complex64)
    rungs = torch.tensor([2, 5])
    x_t, _ = process.q_sample(x0, rungs)
    y = process.last_sample_measurement.samples
    weights = process.dcf[rungs] * process.sample_masks[rungs]
    expected = sample_projection(
        None,
        y,
        weights,
        process.nufft,
        process.trajectory,
        iterations=process.least_squares_iterations,
    )
    torch.testing.assert_close(x_t, fft2c(expected))


def test_x_t_carries_no_graph() -> None:
    """The solve runs without autograd: k NUFFT pairs per step would otherwise be retained."""
    proc = _process(im_size=(32, 32), num_spokes=32, samples_per_spoke=32)
    x0 = torch.randn(1, 1, 32, 32, dtype=torch.complex64, requires_grad=True)
    x_t, _ = proc.q_sample(x0, torch.tensor([3]))
    x_t.abs().sum().backward()
    assert x0.grad is None or not x0.grad.any(), "a degraded rung back-propagated into x_start"


@pytest.mark.parametrize("bad", [0, -1, 2.0, True, "8"])
def test_an_unusable_iteration_count_raises(bad) -> None:
    with pytest.raises(ValueError, match="least_squares_iterations"):
        _process(
            im_size=(32, 32), num_spokes=32, samples_per_spoke=32, least_squares_iterations=bad
        )


def test_the_iteration_count_is_read_and_stamped() -> None:
    proc = _process(
        im_size=(32, 32), num_spokes=32, samples_per_spoke=32, least_squares_iterations=3
    )
    assert proc.least_squares_iterations == 3
    assert proc.measurement_estimate_record() == {"method": "least_squares_cg", "iterations": 3}


@pytest.mark.parametrize("train_mode", [True, False])
def test_training_x_t_and_the_sampler_start_are_the_same_estimate(process, train_mode) -> None:
    """Training degrades via ``q_sample``; the validation sampler via ``rung_measurement``."""
    from spectramr.models.diffusion.cold_rung import rung_measurement

    process.train(train_mode)
    x0 = as_interleaved(torch.randn(2, 2, *IM, dtype=torch.complex64))
    rungs = torch.tensor([1, 6])
    trained, coverage = process.q_sample(x0, rungs)
    measurement, mask = rung_measurement(process, rungs, x0)
    process.train(False)
    torch.testing.assert_close(measurement, trained)
    torch.testing.assert_close(mask, coverage.expand_as(mask).float())


def test_offgrid_process_has_no_grid_data_consistency_method() -> None:
    # The refusing override was deleted with the base method it overrode; neither had a caller.
    assert not hasattr(OffGridPrefixProcess, "apply_data_consistency")
