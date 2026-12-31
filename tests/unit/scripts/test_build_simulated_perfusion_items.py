"""The simulated perfusion items hold the curves of their stated maps."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.index.solver_items_index import build_solver_items_index
from tests.unit.data._series_items import load

build = load("build_simulated_perfusion_items")


def _brute(aif_fine: np.ndarray, rate: float, step: float) -> np.ndarray:
    """``int aif(s) exp(-rate (t - s)) ds`` of a piecewise linear input, one step at a time."""
    out, keep = np.zeros_like(aif_fine), np.exp(-rate * step)
    for i in range(1, len(out)):
        out[i] = out[i - 1] * keep + step * (aif_fine[i - 1] * keep + aif_fine[i]) / 2
    return out


def test_a_tofts_curve_is_the_convolution_of_its_maps() -> None:
    item = build.tofts(np.random.default_rng(3))
    time, aif = item["arrays"]["time"][0], item["arrays"]["aif"][0]
    ktrans, ve, vp, kep = (item["references"][n][0] for n in ("ktrans", "ve", "vp", "kep"))
    assert np.allclose(kep, ktrans / ve)
    fine, _ = build._axis(120, 2.0)
    shifted = build.parker_population_aif((fine - 20).clamp_min(0)).numpy() * (fine >= 20).numpy()
    curve = ktrans[5, 7] * _brute(shifted, kep[5, 7], build.FINE) + vp[5, 7] * shifted
    assert np.allclose(item["data"][:, 5, 7], curve[::20], rtol=1e-9, atol=1e-12)
    assert np.allclose(aif, shifted[::20]) and np.allclose(np.diff(time), 2.0)


def test_the_dsc_curves_conserve_volume_and_come_back_to_baseline() -> None:
    item = build.dsc(np.random.default_rng(3))
    maps = {k: v[0] for k, v in item["references"].items()}
    assert np.allclose(maps["cbv"], maps["cbf"] * maps["mtt"])
    volume = item["data"].sum(0) / item["arrays"]["aif"][0].sum()
    assert np.allclose(volume, maps["cbv"], rtol=1e-2)
    assert (item["data"][-1] < 0.01 * item["data"].max(0)).all()
    assert set(np.unique(maps["tmax"])) == {0, 1, 2, 3}


def test_a_bolus_peaks_where_its_parameters_say() -> None:
    item = build.bolus(np.random.default_rng(3))
    t0, alpha, beta = (item["references"][n][0] for n in ("t0", "alpha", "beta"))
    peak = item["arrays"]["time"][0][item["data"].argmax(0)]
    assert np.abs(peak - (t0 + alpha * beta)).max() <= 1
    assert item["data"].max() == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("kind", build.KINDS)
def test_a_build_is_repeatable_and_marked(tmp_path, kind) -> None:
    data = []
    for run in ("a", "b"):
        out = ["--out", str(tmp_path / run), "--manifest", str(tmp_path / f"{run}.json")]
        build.main(["--kind", kind, "--items", "2", *out])
        records = build_solver_items_index(tmp_path / f"{run}.json")
        assert len(records) == 2 and all(r["solver_item"].simulated for r in records)
        data.append(np.load(records[1]["primary_path"]))
    assert np.array_equal(*data)
