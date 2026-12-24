"""Contract tests for the golden-angle spiral degradation (CPU, 64x64, no generator build)."""

from __future__ import annotations

import itertools
import subprocess
import sys

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.diffusion import forward_process_registry as reg
from spectramr.models.diffusion.noncartesian_spiral_process import NonCartesianSpiralProcess
from tests.utils.pipe_menon_oracle import DenseSolverConstants, sparse_kernel, torch_prefix_dcf

IM = (64, 64)
INTERLEAVES = 16
#: 35 rungs like the cohort ladder: R=1, then 34 steps up to R=16.
LADDER = [1.0, *torch.logspace(0.0969, 1.2041, 34).tolist()]


@pytest.fixture(scope="module", autouse=True)
def _private_cache_root(tmp_path_factory):
    """Builds read and write a private build cache, never the user's."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path_factory.mktemp("offgrid_cache")))
        yield


def _kwargs(**overrides) -> dict:
    kwargs = {
        "num_interleaves": INTERLEAVES,
        "im_size": IM,
        "num_timesteps": len(LADDER),
        "max_acceleration": 16.0,
        "base_acceleration": 1.0,
        "schedule_kwargs": {"acceleration_range": list(LADDER)},
    }
    kwargs.update(overrides)
    return kwargs


@pytest.fixture(scope="module")
def process() -> NonCartesianSpiralProcess:
    return NonCartesianSpiralProcess(**_kwargs())


def test_prefixes_are_nested_across_every_rung(process) -> None:
    masks = process.sample_masks > 0
    assert not bool((masks[1:] & ~masks[:-1]).any()), "a coarser rung re-acquired a sample"
    assert process.nesting_leak_report() == []


def test_budgets_strictly_decrease_and_end_mid_interleave(process) -> None:
    budgets = process.units_per_rung.tolist()
    assert len(budgets) == len(LADDER)
    assert all(a > b for a, b in itertools.pairwise(budgets)), budgets
    assert budgets[0] == INTERLEAVES * process.samples_per_interleave
    # The unit is one sample, so most rungs truncate their last interleave part-way.
    assert any(b % process.samples_per_interleave for b in budgets)


def test_trajectory_lies_inside_the_extent() -> None:
    full = NonCartesianSpiralProcess(**_kwargs())
    assert float(full.trajectory.abs().max()) <= torch.pi + 1e-6
    narrow = NonCartesianSpiralProcess(**_kwargs(trajectory_extent=0.5, phase_encode_axis=-1))
    assert float(narrow.trajectory[1].abs().max()) <= 0.5 * torch.pi + 1e-6
    assert float(narrow.trajectory[0].abs().max()) > 0.9 * torch.pi


def test_each_rung_density_is_unit_gain_on_its_own_samples(process) -> None:
    """Pipe-Menon's condition: the kernel-weighted DCF sums to the same value at every sample.

    Measured as the mean |K_t w_t / median - 1| over rung t's prefix. The full trajectory's
    weights reused on a truncated prefix fail it (planted below), which an image-domain gain
    does not separate from aliasing.
    """
    cells = process._grid_cells(process.trajectory)
    rows, cols, vals = sparse_kernel(cells, DenseSolverConstants())

    def error(dcf: torch.Tensor, t: int) -> float:
        n = int(process.units_per_rung[t])
        inside = (rows < n) & (cols < n)
        kernel = torch.sparse_coo_tensor(
            torch.stack([rows[inside], cols[inside]]), vals[inside], (n, n), check_invariants=False
        )
        density = torch.sparse.mm(kernel, dcf[:n].double()[:, None])[:, 0]
        return float((density / density.median() - 1.0).abs().mean())

    errors = [error(process.dcf[t], t) for t in range(len(LADDER))]
    assert max(errors) < 0.02, errors
    planted = [error(process.dcf[0], t) for t in range(1, len(LADDER))]
    assert max(planted) > 0.05, f"the reused full-trajectory DCF went unnoticed: {planted}"


def test_the_r1_rung_is_the_identity(process) -> None:
    k = fft2c(torch.randn(2, 3, *IM, dtype=torch.complex64))
    x_t, _ = process.q_sample(k, torch.zeros(2, dtype=torch.long))
    assert torch.equal(x_t, k)


def test_the_native_prefix_solve_agrees_in_shape_with_the_dense_solver(process) -> None:
    """Drift of the NUFFT grid's kernel from the retired dense solver's: mean 1-2 %, never in bits (2026-12-09)."""
    cells = process._grid_cells(process.trajectory)
    kept = process.sample_masks.sum(dim=1).round().long()
    oracle = torch_prefix_dcf(cells, kept, DenseSolverConstants())
    live = process.dcf
    inside = oracle > 0
    rel = ((live - oracle).abs() / oracle.clamp_min(1e-12))[inside]
    assert float(rel.mean()) < 0.03, float(rel.mean())
    assert not bool(live[~inside].any())
    assert bool(torch.allclose(live.sum(1) / kept, torch.ones(len(kept)), atol=1e-4))


def test_the_build_runs_the_owners_prefix_dcf_and_stamps_it(monkeypatch, tmp_path) -> None:
    from spectramr.infrastructure.physics.nufft import dispatch

    seen = []
    real = dispatch.prefix_dcf
    monkeypatch.setattr(dispatch, "prefix_dcf", lambda *a, **k: seen.append(a[0]) or real(*a, **k))
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path))
    ladder = {"acceleration_range": [1.0, 2.0, 4.0]}
    p = NonCartesianSpiralProcess(
        **_kwargs(num_interleaves=4, num_timesteps=3, schedule_kwargs=ladder)
    )
    assert seen == ["native"] and p._dcf_identity()["solver"] == "nufft2d_prefix_dcf"
    assert p.measurement_estimate_record()["dcf"] == {"solver": "nufft2d_prefix_dcf", "device": "cpu"}


@pytest.mark.gpu
def test_a_cuda_run_builds_the_dcf_on_the_device_and_stamps_it(monkeypatch, tmp_path) -> None:
    """The run device reaches the process (``device=``), so the prefix DCF solves on CUDA and the key differs."""
    from spectramr.infrastructure.physics.nufft import dispatch

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    seen = []
    real = dispatch.prefix_dcf
    monkeypatch.setattr(dispatch, "prefix_dcf", lambda *a, **k: seen.append(a[1].device.type) or real(*a, **k))
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path))
    kw = _kwargs(num_interleaves=4, num_timesteps=3, schedule_kwargs={"acceleration_range": [1.0, 2.0, 4.0]})
    cuda = NonCartesianSpiralProcess(**kw, device="cuda")
    host = NonCartesianSpiralProcess(**kw)
    assert seen == ["cuda", "cpu"]
    assert cuda.measurement_estimate_record()["dcf"]["device"] == "cuda"
    assert cuda.dcf.device.type == "cpu" and cuda._dcf_identity() != host._dcf_identity()
    assert float(((cuda.dcf - host.dcf).abs().max()) / host.dcf.max()) < 1e-4


def test_covered_bins_match_the_truth_at_every_rung(process) -> None:
    """Coverage marks only bins the spiral prefix pins down: on a sample or locally Nyquist-dense.

    Nearest-bin rounding also counted the bins between turns (about R cells apart), where the
    least-squares ``x_t`` is undetermined; there the ratio missed by 10-15% at 256x256.
    """
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, IM[0]), torch.linspace(-1, 1, IM[1]), indexing="ij"
    )
    image = ((xx / 0.7) ** 2 + (yy / 0.9) ** 2 < 1).float() + 0.6 * ((xx - 0.2) ** 2 + yy**2 < 0.05)
    truth = fft2c((image * torch.exp(0.5j * xx))[None, None].to(torch.complex64))[0, 0]
    rungs = torch.arange(1, len(LADDER))
    x_t, coverage = process.q_sample(truth.expand(len(rungs), 1, *IM).clone(), rungs)
    cov = coverage[:, 0]
    assert bool((cov.sum((-2, -1)) > 0).all())
    ratio = (cov * truth.conj() * x_t[:, 0]).sum((-2, -1)) / (cov * truth.abs() ** 2).sum((-2, -1))
    assert (ratio - 1).abs().max() < 0.02, (ratio - 1).abs().tolist()


def test_a_coarse_rung_degrades(process) -> None:
    k = fft2c(torch.randn(1, 1, *IM, dtype=torch.complex64))
    x_t, coverage = process.q_sample(k, torch.tensor([len(LADDER) - 1]))
    assert not torch.allclose(x_t, k)
    assert coverage.shape == (1, 1, *IM)


def test_a_readout_below_nyquist_raises() -> None:
    with pytest.raises(ValueError, match="samples_per_interleave to at least"):
        NonCartesianSpiralProcess(**_kwargs(samples_per_interleave=64))


def test_a_spoke_knob_is_refused_not_swallowed() -> None:
    with pytest.raises(TypeError, match="num_spokes"):
        NonCartesianSpiralProcess(**_kwargs(num_spokes=64))


def test_the_registry_builds_the_spiral() -> None:
    process = reg.build_forward_process(
        "golden_angle_spiral",
        **_kwargs(
            num_interleaves=4,
            num_timesteps=3,
            schedule_kwargs={"acceleration_range": [1.0, 2.0, 4.0]},
        ),
    )
    assert isinstance(process, NonCartesianSpiralProcess)


def test_the_name_is_reachable_from_a_cold_import() -> None:
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from spectramr.models.diffusion.forward_process_registry import "
            "list_forward_processes as f; print('golden_angle_spiral' in f())",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == "True"
