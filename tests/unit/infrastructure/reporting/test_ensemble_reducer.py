"""SPEC-LIFECYCLE-001 U6/U7: streaming ensemble reducer, its reader and the per-scan variance map."""

import numpy as np
import pytest
import torch

from spectramr.config.schemas.evaluation_protocol import EnsembleSpec
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.reporting.ensemble_reducer import (
    EnsembleReducer,
    UncertaintyBundle,
    plan_residency,
    read_uncertainty_estimates,
    variance_error_spearman,
    variance_map_per_scan,
    write_uncertainty_estimates,
)

GB = 1024**3
_SPEC = EnsembleSpec(name="e", replicate_group="g")


class _Scale(torch.nn.Module):
    def __init__(self, s: float) -> None:
        super().__init__()
        self.s = s

    def forward(self, x):
        return x * self.s


def test_the_reader_raises_on_a_missing_npz(tmp_path):
    with pytest.raises(ConfigurationError, match="uncertainty_estimates"):
        read_uncertainty_estimates(tmp_path / "uncertainty_estimates.npz")


def test_the_reader_raises_on_missing_keys_and_reads_a_good_file(tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, predictions=np.zeros((2, 4, 4)))
    with pytest.raises(ConfigurationError, match="lacks"):
        read_uncertainty_estimates(bad)
    good = tmp_path / "good.npz"
    z = np.ones((2, 4, 4), dtype=np.float32)
    np.savez(good, predictions=z, targets=z, uncertainties=z)
    assert read_uncertainty_estimates(good).uncertainties.shape == (2, 4, 4)


def test_k_members_stay_within_the_16_gb_budget():
    plan = plan_residency(_SPEC, k=8, param_bytes=3 * GB)
    assert plan.mode == "swap" and plan.peak_bytes <= 16 * GB


def test_auto_keeps_small_ensembles_resident():
    assert plan_residency(_SPEC, k=4, param_bytes=GB).mode == "resident"


def test_residency_refusals():
    with pytest.raises(ConfigurationError, match="budget"):
        plan_residency(EnsembleSpec(name="e", replicate_group="g", residency="resident"), 8, 3 * GB)
    with pytest.raises(ConfigurationError, match="unknown ensemble residency"):
        plan_residency(EnsembleSpec.model_construct(name="e", residency="bogus"), 4, 1)
    with pytest.raises(ConfigurationError, match="k >= 2"):
        EnsembleReducer(_SPEC, lambda i: _Scale(1.0), 1)


@pytest.mark.parametrize("residency", ["resident", "swap"])
def test_welford_matches_the_population_variance_of_the_stacked_members(residency):
    x = torch.randn(2, 8, 8)
    spec = EnsembleSpec(name="e", replicate_group="g", residency=residency)
    builds = []

    def loader(i):
        builds.append(i)
        return _Scale(float(i + 1))

    reducer = EnsembleReducer(spec, loader, 4)
    mean, var = reducer.update(x)
    reducer.update(x)
    stacked = torch.stack([x * s for s in (1.0, 2.0, 3.0, 4.0)])
    assert torch.allclose(mean, stacked.mean(0), atol=1e-6)
    assert torch.allclose(var, stacked.var(0, unbiased=False), atol=1e-6)
    assert len(builds) == (4 if residency == "resident" else 8)


def test_scan_level_spearman_is_one_for_monotone_variance_and_error():
    reducer = EnsembleReducer(_SPEC, lambda i: _Scale(1.0), 3)
    assert reducer.scan_spearman([0.1, 0.2, 0.3, 0.4], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    assert reducer.scan_spearman([0.1, 0.2, 0.3], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)


def test_variance_map_is_written_per_scan(tmp_path):
    samples = torch.randn(4, 8, 8)
    path = variance_map_per_scan(samples, "scan_01", tmp_path)
    assert path.name == "scan_01_variance.npy"
    np.testing.assert_allclose(np.load(path), samples.var(0, unbiased=False).numpy(), atol=1e-6)
    with pytest.raises(ConfigurationError, match="S>=2"):
        variance_map_per_scan(samples[:1], "s", tmp_path)
    with pytest.raises(ConfigurationError, match="bare file name"):
        variance_map_per_scan(samples, "../x", tmp_path)
    four = torch.randn(3, 2, 4, 4)  # [S, C, H, W]: leading dims are kept
    assert np.load(variance_map_per_scan(four, "c", tmp_path)).shape == (2, 4, 4)


def test_the_bundle_statistic_reads_scans_on_the_first_axis():
    err = torch.arange(1.0, 5.0).reshape(4, 1, 1).expand(4, 3, 3)
    bundle = UncertaintyBundle(err, torch.zeros_like(err), err**2)
    scan, pixel = variance_error_spearman(bundle)
    assert scan == pytest.approx(1.0) and pixel == pytest.approx(1.0)


def test_the_writer_round_trips_through_the_reader(tmp_path):
    z = torch.rand(2, 4, 4)
    path = write_uncertainty_estimates(tmp_path / "e" / "uncertainty_estimates.npz", UncertaintyBundle(z, z, z))
    assert torch.allclose(read_uncertainty_estimates(path).uncertainties, z)


@pytest.mark.differential
def test_the_variance_map_bytes_equal_np_save(tmp_path):
    samples = torch.rand(3, 2, 4, 4)
    got = variance_map_per_scan(samples, "c", tmp_path)
    np.save(tmp_path / "old.npy", samples.var(dim=0, unbiased=False).numpy())
    assert got.read_bytes() == (tmp_path / "old.npy").read_bytes()


@pytest.mark.differential
def test_the_bundle_bytes_equal_np_savez(tmp_path):
    z = [torch.rand(2, 4, 4) for _ in range(3)]
    bundle = UncertaintyBundle(*z)
    got = write_uncertainty_estimates(tmp_path / "new" / "uncertainty_estimates.npz", bundle)
    (tmp_path / "old").mkdir()
    np.savez(
        tmp_path / "old" / "uncertainty_estimates.npz",
        **{k: getattr(bundle, k).numpy() for k in ("predictions", "targets", "uncertainties")},
    )
    assert got.read_bytes() == (tmp_path / "old" / "uncertainty_estimates.npz").read_bytes()
