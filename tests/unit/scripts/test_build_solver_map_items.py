"""The scripts that write map items: forward models against closed forms, and honest records."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from spectramr.data.index.solver_items_index import build_solver_items_index

FOLDER = Path(__file__).resolve().parents[3] / "scripts" / "data"


@pytest.fixture(autouse=True)
def _scripts_on_the_path(monkeypatch) -> Iterator[None]:
    monkeypatch.syspath_prepend(str(FOLDER))
    yield
    for name in [n for n in sys.modules if n.startswith(("build_", "_solver_item", "_water_fat"))]:
        del sys.modules[name]


@pytest.mark.parametrize("script", ["build_simulated_map_items", "build_simulated_flow_items"])
def test_every_simulated_set_is_marked_and_repeatable(tmp_path, script: str) -> None:
    build = importlib.import_module(script)
    data: list[dict[str, np.ndarray]] = []
    for run in ("a", "b"):
        build.main(["--root", str(tmp_path / run), "--manifests", str(tmp_path / f"m_{run}")])
        first = {}
        for name in build.SETS:
            manifest = tmp_path / f"m_{run}" / f"solver_items_{name}.json"
            records = build_solver_items_index(manifest)
            assert len(records) == 3 and all(r["solver_item"].simulated for r in records)
            first[name] = np.load(records[0]["primary_path"])
        data.append(first)
    assert all(np.array_equal(data[0][n], data[1][n]) for n in build.SETS)


def test_the_steady_state_is_the_closed_form() -> None:
    build = importlib.import_module("build_simulated_map_items")
    t1, t2, tr, flip = 800.0, 60.0, 6.0, np.deg2rad(40)
    turn = np.linspace(0, 2 * np.pi, 7)
    e1, e2, c = np.exp(-tr / t1), np.exp(-tr / t2), np.cos(flip)
    below = (1 - e1 * c) * (1 - e2 * np.cos(turn)) - e2 * (e1 - c) * (e2 - np.cos(turn))
    form = (1 - e1) * np.sin(flip) * np.abs(1 - e2 * np.exp(-1j * turn)) / below
    state = build.steady_state(np.float64(t1), np.float64(t2), turn, tr, 40.0)
    assert np.allclose(np.abs(state), form, rtol=1e-12)


def test_a_sphere_has_the_field_of_the_dipole_kernel() -> None:
    """``k -> 1/3 - k_z^2/k^2`` applied to the sphere, away from it and from the periodic images."""
    build = importlib.import_module("build_simulated_flow_items")
    grid = np.indices(build.VOLUME) - np.array([24, 32, 32])[:, None, None, None]
    ball = (grid**2).sum(0) <= 5.0**2
    k = np.stack(np.meshgrid(*map(np.fft.fftfreq, build.VOLUME), indexing="ij"))
    square = (k**2).sum(0)
    kernel = np.where(square > 0, 1 / 3 - k[0] ** 2 / np.where(square > 0, square, 1), 0)
    made = np.fft.ifftn(np.fft.fftn(ball) * kernel).real
    radius = (3 * ball.sum() / (4 * np.pi)) ** (1 / 3)
    form = build.sphere_field((24, 32, 32), radius, 1.0)
    shell = ((grid**2).sum(0) > 8**2) & ((grid**2).sum(0) < 13**2)
    assert ((made - form)[shell] ** 2).sum() < 1e-2 * (form[shell] ** 2).sum()


def test_the_echo_fit_returns_what_made_the_echoes() -> None:
    fit = importlib.import_module("_water_fat")
    te, frequency = 1.3 + 2.0 * np.arange(12), fit.FAT_PPM * 123.25
    share = np.array([[0.05, 0.3, 0.8]])
    b0, rate = np.array([[-110.0, 20.0, 140.0]]), np.array([[0.02, 0.05, 0.03]])
    water_fat = np.stack([1 - share, share])
    signal = np.tensordot(fit.species(te, frequency, fit.FAT_AMPLITUDE), water_fat, 1)
    signal = signal * np.exp((2j * np.pi * 1e-3 * b0 - rate) * te[:, None, None])
    got = fit.fit_echoes(signal, te, frequency, fit.FAT_AMPLITUDE, np.ones((1, 3), bool))
    assert np.allclose(got["fat_fraction"], share, atol=1e-3)
    assert np.allclose(got["b0"], b0, atol=0.1) and np.allclose(got["r2star"], rate, atol=1e-3)


def test_the_echoes_an_item_holds_do_not_reach_its_reference() -> None:
    build = importlib.import_module("build_sparcq_phantom_items")
    frequency = build.FAT_PPM * build.LARMOR
    share, b0 = np.array([[0.1, 0.4]]), np.array([[30.0, -60.0]])
    basis = importlib.import_module("_water_fat").species(
        build.TE_MS, frequency, build.FAT_AMPLITUDE
    )
    signal = np.tensordot(basis, np.stack([1 - share, share]), 1)
    signal = signal * np.exp((2j * np.pi * 1e-3 * b0 - 0.02) * build.TE_MS[:, None, None])
    held = [1, 3, 5, 7, 9, 11]
    spoiled = signal.copy()
    spoiled[held] = 1j
    fit, region = build._reference(spoiled, held)
    assert region.all() and np.allclose(fit["fat_fraction"], share, atol=1e-3)
    assert not np.allclose(build._reference(spoiled)[0]["fat_fraction"], share, atol=1e-2)


def test_the_inversion_pair_has_the_uni_it_was_made_from() -> None:
    build = importlib.import_module("build_qmrlab_map_items")
    uni = np.linspace(-0.5, 0.5, 21)
    first, second = build.inversion_pair(uni)
    assert np.allclose(first * second / (first**2 + second**2), uni)
    assert np.all(np.abs(first) <= np.abs(second) + 1e-12)


def test_an_octave_text_matrix_and_the_b_value_of_a_gradient_pair(tmp_path) -> None:
    build = importlib.import_module("build_qmrlab_map_items")
    lines = ["# name: Mat", "# type: scalar", "3", "# name: Mat", "# type: matrix"]
    lines += ["# rows: 2", "# columns: 2", " 1 2", " 3 4", ""]
    path = tmp_path / "fit.mat"
    path.write_text("\n".join(lines))
    assert build.octave_matrix(path, "Mat").tolist() == [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="no matrix 'Other'"):
        build.octave_matrix(path, "Other")
    # 40 mT/m, Delta 40 ms, delta 20 ms: (2 pi 42.576e6 * 0.04 * 0.02)^2 * 0.03333 s/m^2.
    b = build.b_values(np.array(0.04), np.array(0.04), np.array(0.02))
    assert b == pytest.approx(1526.65, rel=1e-4)


def test_the_g_factor_of_kernels_that_copy_a_coil_is_known() -> None:
    """One coil whose missing columns repeat a neighbour: unit noise in every sample."""
    build = importlib.import_module("build_m4raw_gfactor_items")
    weights = np.zeros((len(build.TAPS), 1), dtype=complex)
    weights[build.TAPS.index((0, -1))] = 1
    combine = np.ones((1, 16, 16), dtype=complex)
    g = build.pseudo_replica(weights, combine, np.eye(1), 2000, seed=0)
    x = np.arange(16) - 8
    expected = np.abs(1 + np.exp(2j * np.pi * x / 16)) / 2
    assert np.abs(g - expected[None]).max() < 0.08


def test_kernels_fitted_to_a_shift_invariant_signal_restore_it() -> None:
    build = importlib.import_module("build_m4raw_gfactor_items")
    rows, columns = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
    wave = np.exp(1j * (0.7 * rows + 1.1 * columns))
    block = np.array([1.0, 0.5j])[:, None, None] * wave
    weights = build.fit_kernels(block)
    near = [np.roll(block, (-dr, -dc), (1, 2)) for dr, dc in build.TAPS]
    made = np.einsum("shw,sd->dhw", np.concatenate(near), weights)
    assert np.allclose(made[:, 1:-1, 1:-1], block[:, 1:-1, 1:-1])
