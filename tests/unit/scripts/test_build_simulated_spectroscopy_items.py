"""The simulated decays hold the lines they state."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.index.solver_items_index import build_solver_items_index
from tests.unit.data._series_items import load

build = load("build_simulated_spectroscopy_items")


def _line_sum(refs: dict, at: tuple) -> np.ndarray:
    t = np.arange(build.SAMPLES) * build.DWELL
    a, f, w, p = (refs[k][0][at] for k in build.UNITS)
    return (a[:, None] * np.exp(1j * (2 * np.pi * f[:, None] * t + p[:, None]) - np.pi * w[:, None] * t)).sum(0)  # fmt: skip


def test_a_voxel_is_the_sum_of_its_lines_and_naa_lies_below_water() -> None:
    item = build.voxels(np.random.default_rng(0), 0.0)
    refs = item["references"]
    assert np.allclose(item["data"][:, 2, 3], _line_sum(refs, (slice(None), 2, 3)))
    # 2.69 ppm at 127.7 MHz; the carrier is on water, and f grows with ppm.
    assert refs["frequencies_hz"][0][0].mean() == pytest.approx(-343.6, abs=1)
    start = item["arrays"]["initial"][0][:, 0]
    assert np.abs(start - refs["frequencies_hz"][0].reshape(3, -1).T).max() < 5


def test_a_basis_voxel_is_its_metabolites_shifted_broadened_and_turned() -> None:
    item = build.basis(np.random.default_rng(0), 0.0)
    signals, t = item["arrays"]["basis"][0], np.arange(build.SAMPLES) * build.DWELL
    a, s, d = (item["references"][k][0][:, 2, 3] for k in ("amplitudes", "shifts_hz", "broadenings_hz"))  # fmt: skip
    turned = np.exp(1j * (2 * np.pi * s[:, None] * t) - np.pi * d[:, None] * t) * signals
    expected = (a[:, None] * turned).sum(0) * np.exp(1j * item["references"]["phase_rad"][0][2, 3])
    assert np.allclose(item["data"][:, 2, 3], expected)
    # Creatine: 3 and 2 protons at 3.03 and 3.91 ppm of 127.7 MHz, below the carrier on water.
    spectrum = np.abs(np.fft.fft(signals[1], 8 * build.SAMPLES))
    hertz = np.fft.fftfreq(8 * build.SAMPLES, build.DWELL)
    high, low = (spectrum[np.abs(hertz - f) < 10].max() for f in (-213.2, -100.9))
    assert spectrum.max() == high and low / high == pytest.approx(2 / 3, abs=0.02)


def test_the_decays_are_sorted_and_the_signal_lacks_the_water() -> None:
    refs = build.decays(np.random.default_rng(0), 0.0)["references"]
    assert (np.diff(refs["frequencies_hz"][0], axis=1) > 0).all()
    assert np.allclose(refs["whole"][0][4, 0, 0], _line_sum(refs, (4,)))
    without = {k: (refs[k][0][:, :3],) for k in build.UNITS}
    assert np.allclose(refs["signal"][0][4, 0, 0], _line_sum(without, (4,)))


@pytest.mark.parametrize("kind", build.KINDS)
def test_a_build_is_marked_and_states_its_dwell_time(tmp_path, kind) -> None:
    out = ["--out", str(tmp_path / "x"), "--manifest", str(tmp_path / "x.json")]
    build.main(["--kind", kind, "--items", "2", *out])
    stated = [r["solver_item"] for r in build_solver_items_index(tmp_path / "x.json")]
    assert len(stated) == 2 and all(i.simulated for i in stated)
    assert all(i.parameters["dt"] == 5e-4 for i in stated)
    if kind == "basis":
        assert stated[0].parameters["f0_mhz"] == pytest.approx(127.7, abs=0.1)
