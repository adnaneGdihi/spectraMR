"""The off-grid build cache: parity, key coverage, warm path, estimator pin (CPU, 32x32)."""

from __future__ import annotations

import time

import pytest
import torch

from spectramr.models.diffusion import offgrid_build_cache as cache
from spectramr.models.diffusion.noncartesian_spiral_process import NonCartesianSpiralProcess
from spectramr.models.diffusion.noncartesian_spoke_process import NonCartesianSpokeProcess

IM = (32, 32)
LADDER = [1.0, 2.0, 4.0, 8.0]


@pytest.fixture(autouse=True)
def _private_cache_root(tmp_path, monkeypatch):
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path / "cache"))


def _spoke(**overrides) -> NonCartesianSpokeProcess:
    kwargs = {
        "num_spokes": 48,
        "samples_per_spoke": 64,
        "im_size": IM,
        "num_timesteps": len(LADDER),
        "max_acceleration": 8.0,
        "schedule_kwargs": {"acceleration_range": list(LADDER)},
    }
    kwargs.update(overrides)
    return NonCartesianSpokeProcess(**kwargs)


def _spiral(**overrides) -> NonCartesianSpiralProcess:
    kwargs = {
        "num_interleaves": 8,
        "im_size": IM,
        "num_timesteps": len(LADDER),
        "max_acceleration": 8.0,
        "schedule_kwargs": {"acceleration_range": list(LADDER)},
    }
    kwargs.update(overrides)
    return NonCartesianSpiralProcess(**kwargs)


def _products(process) -> dict[str, torch.Tensor]:
    return {"dcf": process.dcf, "grid_coverage": process.grid_coverage}


def _files(tmp_path) -> list:
    return sorted((tmp_path / "cache").rglob("*.pt"))


@pytest.mark.parametrize("build", [_spoke, _spiral])
def test_a_warm_build_is_bit_identical_and_skips_the_solves(build, tmp_path, monkeypatch) -> None:
    cold = build()
    assert len(_files(tmp_path)) == 1

    def refuse(*args, **kwargs):
        raise AssertionError("a warm build recomputed a cached product")

    cls = type(cold)
    monkeypatch.setattr(cls, "_build_dcf", refuse)
    monkeypatch.setattr(cls, "_build_grid_coverage", refuse)
    warm = build()
    for name, value in _products(cold).items():
        assert torch.equal(getattr(warm, name), value), name
        assert getattr(warm, name).dtype == value.dtype, name


@pytest.mark.parametrize("build", [_spoke, _spiral])
def test_an_uncached_build_equals_the_cached_one(build, monkeypatch) -> None:
    cached = build()
    monkeypatch.setattr(cache, "build_identity", lambda process: None)
    uncached = build()
    for name, value in _products(cached).items():
        assert torch.equal(getattr(uncached, name), value), name


@pytest.mark.parametrize(
    ("build", "overrides"),
    [
        (_spoke, {"num_spokes": 50}),
        (_spoke, {"samples_per_spoke": 48}),
        (_spoke, {"im_size": (32, 48)}),
        (_spoke, {"trajectory_extent": 0.8, "phase_encode_axis": -1}),
        (_spoke, {"schedule_kwargs": {"acceleration_range": [1.0, 2.0, 4.0, 6.0]}}),
        (_spiral, {"num_interleaves": 6}),
        (_spiral, {"num_turns": 3.0}),
        (_spiral, {"samples_per_interleave": 400}),
    ],
)
def test_every_build_input_moves_the_key(build, overrides, tmp_path) -> None:
    build()
    build(**overrides)
    assert len(_files(tmp_path)) == 2, f"{overrides} reused the base build's cache file"


def test_density_settings_move_the_key() -> None:
    process = _spoke()
    raw = process.trajectory
    identity = cache.build_identity(process)
    tensors = {"raw": raw, "trajectory": raw, "units": process.units_per_rung}
    base = cache.build_cache_key(identity, tensors)
    changed = {**identity, "dcf": {"density_compensation": "iterative"}}
    assert cache.build_cache_key(changed, tensors) != base
    nudged = {**tensors, "raw": raw + 1e-7}
    assert cache.build_cache_key(identity, nudged) != base


def test_a_file_holding_another_key_raises(tmp_path) -> None:
    root = tmp_path / "cache"
    cache.write_build(root, "a" * 64, {"dcf": torch.ones(2)})
    (root / "offgrid_process_build" / f"{'a' * 64}.pt").rename(
        root / "offgrid_process_build" / f"{'b' * 64}.pt"
    )
    with pytest.raises(cache.OffGridBuildCacheError, match="does not hold"):
        cache.read_build(root, "b" * 64)


def test_a_process_without_a_dcf_identity_is_not_cached(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(NonCartesianSpokeProcess, "_dcf_identity", lambda self: None)
    _spoke()
    assert _files(tmp_path) == []


#: Pins ESTIMATOR_VERSION to the values it produces. When this fails, the DCF solve, coverage
#: rule changed: bump ESTIMATOR_VERSION and update these numbers together.
_PINNED_VERSION = 4
_PINNED = {
    "spoke": {
        "dcf_sq_sum": [4094.999] * 4,
        "covered_bins": [520, 231, 105, 61],
    },
    "spiral": {
        "dcf_sq_sum": [2508.341, 1211.862, 599.1055, 296.4053],
        "covered_bins": [234, 99, 49, 23],
    },
}


@pytest.mark.parametrize("kind", ["spoke", "spiral"])
def test_the_estimator_version_is_pinned_to_its_values(kind: str) -> None:
    process = {"spoke": _spoke, "spiral": _spiral}[kind]()
    pinned = _PINNED[kind]
    assert cache.ESTIMATOR_VERSION == _PINNED_VERSION
    torch.testing.assert_close(
        process.dcf.double().pow(2).sum(-1),
        torch.tensor(pinned["dcf_sq_sum"], dtype=torch.float64),
        rtol=1e-4,
        atol=0.0,
    )
    assert process.grid_coverage.sum(dim=(-2, -1)).long().tolist() == pinned["covered_bins"]


def test_build_time_budget() -> None:
    """Loose budget: a cold 32x32 spiral build in seconds, a warm one in well under one."""
    start = time.perf_counter()
    _spiral()
    cold = time.perf_counter() - start
    start = time.perf_counter()
    _spiral()
    warm = time.perf_counter() - start
    print(f"offgrid spiral build at {IM}: cold {cold:.2f} s, warm {warm:.3f} s")
    if cold > 120:
        pytest.skip(f"host too slow to judge the budget (cold {cold:.0f} s)")
    assert warm < max(1.0, 0.5 * cold)


@pytest.mark.differential
def test_a_written_build_reads_back_as_torch_save_wrote_it(tmp_path) -> None:
    products = {"dcf": torch.rand(3, 64), "grid_coverage": torch.rand(16, 16).t()}
    path = cache.write_build(tmp_path / "new", "k" * 64, products)
    torch.save(
        {"format": cache._FORMAT, "key": "k" * 64,
         "products": {k: v.contiguous() for k, v in products.items()}},
        tmp_path / "old.pt",
    )  # fmt: skip
    got = torch.load(path, weights_only=True)
    want = torch.load(tmp_path / "old.pt", weights_only=True)
    assert [got["format"], got["key"], list(got["products"])] == [
        want["format"], want["key"], list(want["products"])]  # fmt: skip
    for k, v in want["products"].items():
        assert got["products"][k].dtype == v.dtype and torch.equal(got["products"][k], v)
    assert cache.read_build(tmp_path / "new", "k" * 64).keys() == products.keys()
