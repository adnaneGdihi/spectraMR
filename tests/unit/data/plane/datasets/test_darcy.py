"""The plane ``DarcyDataset`` and ``make_pde_dataset`` against their owner: the same constructor
and factory, keys in the same order, shapes, dtypes, affines and image aliasing; the solution
solves the owner's discrete operator for the served field (per-stage parity from injected draws
is ``datasets/tests_pde.rs``); the fields equal the owner's in distribution (one item seed, Philox
against PCG64 draws); fixed per item and moved by the run seed and the split; and the option
contract of the Rust family."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from tests.unit.data.plane._frozen_twin import signature_params, twin
from tests.unit.data.plane.datasets._ks import ks_exceeds

owner_mod = twin(__name__, "spectramr.data.datasets.pde_synthetic")


plane_mod = pytest.importorskip("spectramr.data.plane.datasets.darcy", exc_type=ImportError)
native = pytest.importorskip("spectramr_io")

SEEDS = {"run_seed": 3, "split": "val"}
#: Items per side of the distribution comparison.
N_DIST = 48


def test_the_constructor_and_factory_are_the_owners():
    for name in ("DarcyDataset", "make_pde_dataset"):
        ours, owner = getattr(plane_mod, name), getattr(owner_mod, name)
        attr = "__init__" if inspect.isclass(ours) else None
        assert signature_params(ours, attr) == signature_params(owner, attr), name
    assert (
        type(plane_mod.make_pde_dataset("burgers_1d", 1, 8, **SEEDS)).__name__ == "BurgersDataset"
    )
    with pytest.raises(ValueError, match="Unknown PDE problem"):
        plane_mod.make_pde_dataset("heat", 1, 8, **SEEDS)


def test_items_have_the_owners_contract_and_solve_its_operator():
    owner = owner_mod.DarcyDataset(n_samples=2, resolution=12, **SEEDS)
    ours = plane_mod.make_pde_dataset("darcy_2d", 2, 12, length_scale=0.2, **SEEDS)
    for i in range(2):
        o, p = owner[i], ours[i]
        assert list(p.keys()) == list(o.keys()) == ["input", "target", "mri", "file_id"]
        assert p["file_id"] == o["file_id"] == f"darcy_2d_val_{i}"
        for k in ("input", "target", "mri"):
            assert p[k].data.shape == o[k].data.shape == (1, 12, 12, 1)
            assert p[k].data.dtype == o[k].data.dtype == torch.float32
            assert np.array_equal(p[k].affine, o[k].affine)
        assert p["mri"].data.data_ptr() == p["target"].data.data_ptr()
        a = p["input"].data[0, ..., 0].numpy()
        u = p["target"].data[0, ..., 0].numpy()
        assert np.all(u[0] == 0) and np.all(u[:, -1] == 0)
        want = owner_mod._darcy_solve(a)
        assert np.allclose(u, want, rtol=1e-5, atol=1e-7)


def _stats(ds) -> tuple[list[float], list[float]]:
    """Per item: the solution's maximum and the field's lag-1 correlation along the first axis
    (its length scale)."""
    peak, corr = [], []
    for i in range(len(ds)):
        item = ds[i]
        a, u = item["input"].data.double()[0, ..., 0], item["target"].data.double()[0, ..., 0]
        peak.append(float(u.max()))
        corr.append(float((a * torch.roll(a, 1, dims=0)).mean()))
    return peak, corr


def test_values_equal_the_owners_in_distribution():
    want = _stats(owner_mod.DarcyDataset(n_samples=N_DIST, resolution=12, **SEEDS))
    got = _stats(plane_mod.DarcyDataset(n_samples=N_DIST, resolution=12, **SEEDS))
    for name, w, g in zip(("solution max", "lag-1 correlation"), want, got, strict=True):
        assert not ks_exceeds(g, w), name


def test_the_distribution_check_sees_a_changed_length_scale():
    """Planted: a field four times shorter-correlated, and the KS check must say so."""
    _, want = _stats(owner_mod.DarcyDataset(n_samples=N_DIST, resolution=12, **SEEDS))
    plane = plane_mod.DarcyDataset(n_samples=N_DIST, resolution=12, length_scale=0.05, **SEEDS)
    assert ks_exceeds(_stats(plane)[1], want)


def test_items_are_fixed_and_the_run_seed_and_split_move_them():
    a = plane_mod.DarcyDataset(n_samples=2, resolution=8, **SEEDS)
    assert torch.equal(a[1]["target"].data, plane_mod.DarcyDataset(2, 8, **SEEDS)[1]["target"].data)
    assert not torch.equal(a[0]["input"].data, a[1]["input"].data)
    for other in ({"run_seed": 4, "split": "val"}, {"run_seed": 3, "split": "train"}):
        b = plane_mod.DarcyDataset(n_samples=1, resolution=8, **other)
        assert not torch.equal(a[0]["input"].data, b[0]["input"].data), other


def test_options_are_checked():
    options = [
        ("resolution", 8),
        ("length_scale", 0.2),
        ("smoothness", 4.0),
        ("f_const", 1.0),
        ("run_seed", 0),
        ("split", "train"),
        ("precision", "single"),
        ("compute", None),
    ]
    native.DatasetIndex("pde_darcy", [], options)
    with pytest.raises(ValueError, match="forcing"):
        native.DatasetIndex("pde_darcy", [], [*options, ("forcing", 1.0)])
    with pytest.raises(ValueError, match="seed_offset"):
        native.DatasetIndex("pde_darcy", [], [*options, ("seed_offset", 0)])
    with pytest.raises(ValueError, match="resolution"):
        native.DatasetIndex("pde_darcy", [], [("resolution", 2), *options[1:]])


def test_the_solution_is_non_negative_under_positive_forcing():
    ds = plane_mod.DarcyDataset(n_samples=1, resolution=16, f_const=1.0, **SEEDS)
    assert ds[0]["target"].data.min().item() >= -1e-6  # maximum principle, rounding allowed
