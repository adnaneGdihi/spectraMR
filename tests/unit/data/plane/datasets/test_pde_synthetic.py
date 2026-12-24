"""Tests for the synthetic PDE benchmark dataset.

Two solvers ship under ``spectramr.data.plane.datasets`` — Burgers 1-D
(Fourier pseudo-spectral) and Darcy 2-D (5-point FD). These
tests pin numerical sanity invariants that any operator-paper user
relies on:

1. Burgers solution is bounded and not equal to the initial condition
   (the PDE actually evolved the field).
2. Darcy solution respects zero Dirichlet boundary conditions exactly.
3. Darcy solution is non-negative under positive forcing (max principle
   for elliptic operators with positive coefficients and boundary).
4. Determinism: same run seed and split → same data.
5. Item seeds follow the run seed and the split (spectramr_io's rule), so splits share no draw.
6. Factory dispatcher accepts the two known problems and rejects others.
"""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")  # noqa: E402

from spectramr.core.seeding import derive_seed  # noqa: E402
from spectramr.data.index.pde_seed import pde_sample_seed  # noqa: E402
from spectramr.data.plane.datasets.burgers import BurgersDataset  # noqa: E402
from spectramr.data.plane.datasets.darcy import DarcyDataset, make_pde_dataset  # noqa: E402

SEEDS: dict[str, Any] = {"run_seed": 0, "split": "train"}

# ── Burgers ──────────────────────────────────────────────────────────


def test_burgers_shape_and_subject_keys() -> None:
    ds = BurgersDataset(n_samples=2, resolution=64, **SEEDS)
    assert len(ds) == 2
    s = ds[0]
    assert {"input", "target", "mri", "file_id"} <= set(s.keys())
    assert s["input"].shape == (1, 64, 1, 1)
    assert s["target"].shape == (1, 64, 1, 1)


def test_burgers_solution_actually_evolved() -> None:
    """The PDE must produce a target distinct from the initial condition."""
    ds = BurgersDataset(n_samples=1, resolution=128, **SEEDS)
    s = ds[0]
    ic = s["input"].data
    sol = s["target"].data
    assert not torch.allclose(ic, sol, atol=1e-3)


def test_burgers_deterministic() -> None:
    ds_a = BurgersDataset(n_samples=1, resolution=64, **SEEDS)
    ds_b = BurgersDataset(n_samples=1, resolution=64, **SEEDS)
    assert torch.allclose(ds_a[0]["input"].data, ds_b[0]["input"].data)
    assert torch.allclose(ds_a[0]["target"].data, ds_b[0]["target"].data)


@pytest.mark.parametrize(
    "other", [{"run_seed": 1, "split": "train"}, {"run_seed": 0, "split": "val"}]
)
def test_burgers_run_seed_and_split_move_the_draw(other) -> None:
    ds_a = BurgersDataset(n_samples=1, resolution=64, **SEEDS)
    ds_b = BurgersDataset(n_samples=1, resolution=64, **other)
    assert not torch.allclose(ds_a[0]["input"].data, ds_b[0]["input"].data)
    assert ds_b[0]["file_id"] == f"burgers_1d_{other['split']}_0"


def test_the_item_seed_is_spectramr_ios() -> None:
    token = "pde_synthetic|darcy_2d|val|3"
    assert pde_sample_seed(7, "darcy_2d", "val", 3) == derive_seed(7, "data_sample", (token,))
    native = pytest.importorskip("spectramr_io")
    assert pde_sample_seed(7, "darcy_2d", "val", 3) == native.derive_seed(7, "data_sample", [token])


def test_the_seed_is_required() -> None:
    with pytest.raises(TypeError, match="run_seed"):
        BurgersDataset(n_samples=1, resolution=8)  # ty: ignore[missing-argument]


# ── Darcy ────────────────────────────────────────────────────────────


def test_darcy_shape_and_subject_keys() -> None:
    pytest.importorskip("scipy")
    ds = DarcyDataset(n_samples=1, resolution=16, **SEEDS)
    s = ds[0]
    assert s["input"].shape == (1, 16, 16, 1)
    assert s["target"].shape == (1, 16, 16, 1)


def test_darcy_dirichlet_bc_exactly_zero() -> None:
    """Boundary values of u must be exactly 0 (Dirichlet)."""
    pytest.importorskip("scipy")
    ds = DarcyDataset(n_samples=1, resolution=16, **SEEDS)
    sol = ds[0]["target"].data.squeeze()  # (16, 16)
    assert sol[0, :].abs().max().item() < 1e-6
    assert sol[-1, :].abs().max().item() < 1e-6
    assert sol[:, 0].abs().max().item() < 1e-6
    assert sol[:, -1].abs().max().item() < 1e-6


def test_darcy_solution_nonnegative_with_positive_forcing() -> None:
    """Maximum principle: u ≥ 0 when f ≥ 0 and BC = 0."""
    pytest.importorskip("scipy")
    ds = DarcyDataset(n_samples=1, resolution=16, f_const=1.0, **SEEDS)
    sol = ds[0]["target"].data
    assert sol.min().item() >= -1e-6  # allow rounding


# ── Factory ──────────────────────────────────────────────────────────


def test_factory_dispatch_burgers() -> None:
    ds = make_pde_dataset(problem="burgers_1d", n_samples=1, resolution=32, **SEEDS)
    assert isinstance(ds, BurgersDataset)


def test_factory_dispatch_darcy() -> None:
    pytest.importorskip("scipy")
    ds = make_pde_dataset(problem="darcy_2d", n_samples=1, resolution=8, **SEEDS)
    assert isinstance(ds, DarcyDataset)


def test_factory_rejects_unknown_problem() -> None:
    with pytest.raises(ValueError, match="problem"):
        make_pde_dataset(problem="navier_stokes_2d", n_samples=1, resolution=8, **SEEDS)  # ty: ignore[invalid-argument-type]
