"""The plane ``BurgersDataset`` against its owner: the same constructor, keys in the same order,
shapes, dtypes, affines and image aliasing; values equal in distribution (both take the item seed
``pde_sample_seed``, but the plane draws Philox where the owner draws PCG64; per-stage parity from
injected draws and thread independence are ``datasets/tests_pde.rs``); fixed per item and moved by
the run seed and the split; the Rust family's stability refusals; and its option contract."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch

from spectramr.data.precision import PrecisionPlan, active_precision, configure_precision
from tests.unit.data.plane._frozen_twin import signature_params, twin
from tests.unit.data.plane.datasets._ks import ks_exceeds

owner_mod = twin(__name__, "spectramr.data.datasets.pde_synthetic")

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.burgers", exc_type=ImportError)
native = pytest.importorskip("spectramr_io")

SEEDS = {"run_seed": 3, "split": "train"}
#: Items per side of the distribution comparison.
N_DIST = 48


def test_the_constructor_is_the_owners():
    assert signature_params(plane_mod.BurgersDataset, "__init__") == signature_params(
        owner_mod.BurgersDataset, "__init__"
    )


def test_items_have_the_owners_contract():
    owner = owner_mod.BurgersDataset(n_samples=3, resolution=32, **SEEDS)
    ours = plane_mod.BurgersDataset(n_samples=3, resolution=32, **SEEDS)
    assert len(ours) == len(owner) == 3
    for i in range(3):
        o, p = owner[i], ours[i]
        assert list(p.keys()) == list(o.keys()) == ["input", "target", "mri", "file_id"]
        assert p["file_id"] == o["file_id"] == f"burgers_1d_train_{i}"
        for k in ("input", "target", "mri"):
            assert p[k].data.shape == o[k].data.shape == (1, 32, 1, 1)
            assert p[k].data.dtype == o[k].data.dtype == torch.float32
            assert np.array_equal(p[k].affine, o[k].affine)
        assert p["mri"] is not p["target"]
        assert p["mri"].data.data_ptr() == p["target"].data.data_ptr()
        u0 = p["input"].data.double()
        assert abs(float(u0.mean())) < 1e-6 and abs(float(u0.std(unbiased=False)) - 1) < 1e-5
        assert torch.isfinite(p["target"].data).all()


def _stats(ds) -> tuple[list[float], list[float]]:
    """Per item: the solution's standard deviation and the initial condition's lag-1
    autocorrelation (the field's length scale)."""
    spread, corr = [], []
    for i in range(len(ds)):
        item = ds[i]
        u0, ut = item["input"].data.double().reshape(-1), item["target"].data.double().reshape(-1)
        spread.append(float(ut.std(unbiased=False)))
        corr.append(float((u0 * torch.roll(u0, 1)).mean()))
    return spread, corr


def test_values_equal_the_owners_in_distribution():
    want = _stats(owner_mod.BurgersDataset(n_samples=N_DIST, resolution=32, **SEEDS))
    got = _stats(plane_mod.BurgersDataset(n_samples=N_DIST, resolution=32, **SEEDS))
    for name, w, g in zip(("solution std", "lag-1 correlation"), want, got, strict=True):
        assert not ks_exceeds(g, w), name


def test_the_distribution_check_sees_a_changed_viscosity():
    """Planted: ten times the viscosity damps the solution, and the KS check must say so."""
    want, _ = _stats(owner_mod.BurgersDataset(n_samples=N_DIST, resolution=32, **SEEDS))
    got, _ = _stats(plane_mod.BurgersDataset(n_samples=N_DIST, resolution=32, nu=1e-2, **SEEDS))
    assert ks_exceeds(got, want)


def test_items_are_fixed_and_the_run_seed_and_split_move_them():
    a = plane_mod.BurgersDataset(n_samples=2, resolution=16, **SEEDS)
    same = plane_mod.BurgersDataset(2, 16, **SEEDS)
    assert torch.equal(a[1]["target"].data, same[1]["target"].data)
    assert torch.equal(a[-1]["input"].data, a[1]["input"].data)
    for other in ({"run_seed": 4, "split": "train"}, {"run_seed": 3, "split": "val"}):
        b = plane_mod.BurgersDataset(n_samples=2, resolution=16, **other)
        assert not torch.equal(a[0]["input"].data, b[0]["input"].data), other
        assert b[0]["file_id"] == f"burgers_1d_{other['split']}_0"
    with pytest.raises(IndexError):
        a[2]
    clone = pickle.loads(pickle.dumps(a._core))
    assert clone.digest() == a.digest


def test_the_seed_and_split_are_required():
    with pytest.raises(TypeError, match="run_seed"):
        plane_mod.BurgersDataset(n_samples=1, resolution=16, split="train")
    with pytest.raises(TypeError, match="split"):
        plane_mod.BurgersDataset(n_samples=1, resolution=16, run_seed=0)


def test_double_precision_serves_float64():
    before = active_precision()
    configure_precision(PrecisionPlan(mode="double"))
    try:
        item = plane_mod.BurgersDataset(n_samples=1, resolution=16, **SEEDS)[0]
    finally:
        configure_precision(before)
    assert item["input"].data.dtype == item["target"].data.dtype == torch.float64


def test_a_resolution_past_the_heun_limit_is_refused_at_construction():
    plane_mod.BurgersDataset(n_samples=1, resolution=318, **SEEDS)
    with pytest.raises(ValueError, match=r"resolution 319 is beyond the solver's stability limit"):
        plane_mod.BurgersDataset(n_samples=1, resolution=319, **SEEDS)


def test_a_diverged_item_raises_instead_of_serving_nan():
    """Item 0 of run seed 0's training split diverges at N=256; the owner serves it as NaN."""
    ds = plane_mod.BurgersDataset(n_samples=1, resolution=256, run_seed=0, split="train")
    with pytest.raises(
        RuntimeError, match=r"non-finite solution \(split train, seed \d+, resolution 256"
    ):
        ds[0]


_OPTIONS = [
    ("resolution", 16),
    ("length_scale", 0.05),
    ("smoothness", 4.0),
    ("nu", 1e-3),
    ("final_time", 1.0),
    ("n_steps", 500),
    ("run_seed", 0),
    ("split", "train"),
    ("precision", "single"),
    ("compute", None),
]


def test_unknown_retired_or_mistyped_options_raise():
    native.DatasetIndex("pde_burgers", [], _OPTIONS)
    with pytest.raises(ValueError, match="viscosity"):
        native.DatasetIndex("pde_burgers", [], [*_OPTIONS, ("viscosity", 1.0)])
    with pytest.raises(ValueError, match="seed_offset"):
        native.DatasetIndex("pde_burgers", [], [*_OPTIONS, ("seed_offset", 0)])
    typed = [(k, 1 if k == "nu" else v) for k, v in _OPTIONS]
    with pytest.raises(ValueError, match="nu"):
        native.DatasetIndex("pde_burgers", [], typed)


def test_the_solution_has_evolved_from_the_initial_condition():
    item = plane_mod.BurgersDataset(n_samples=1, resolution=128, **SEEDS)[0]
    assert not torch.allclose(item["input"].data, item["target"].data, atol=1e-3)
