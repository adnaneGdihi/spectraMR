"""Sequence estimates and pulse design through ``spectramr analyse``."""

import json

import numpy as np
import pytest

from tests.unit.infrastructure.analysis._route import analyse, text

AXIS = {
    "tau_ms": [0.2, 0.03, 3.0], "weights": [0.4, 0.1, 0.5], "stim_limit_t_m_s": 30.0, "g_scale": 0.35,
}  # fmt: skip


def _spin_echo() -> str:
    from spectramr_io.pulseq import SpinEchoProtocol, write_spin_echo

    return write_spin_echo(
        SpinEchoProtocol(
            tr_ms=100, te_ms=20, matrix=(4, 32), fov_mm=(200, 200), slice_mm=5, dwell_us=10,
            lines=range(4), dummies=0,
        )
    )  # fmt: skip


def test_the_estimates_equal_the_library_and_say_what_they_are_not(tmp_path) -> None:
    import torch
    from spectramr_io import sequence_safety as library
    from spectramr_io.pulseq import read_pulseq

    path = text(tmp_path, "scan.seq", _spin_echo())
    coil = text(tmp_path, "coil.json", json.dumps(dict.fromkeys("xyz", AXIS)))
    inputs = {
        "scan": {"kind": "sequence", "path": path},
        "coil": {"kind": "json", "path": coil},
    }
    step = {
        "name": "sequence_safety",
        "reads": {"sequence": "scan", "safe_hardware": "coil"},
        "options": {"iec": {"reach_m": 0.3}},
    }
    done = analyse(tmp_path, inputs, [step])
    assert done.code == 0
    report, sequence = done.json("sequence_safety.report"), read_pulseq(path)
    gradients = torch.from_numpy(sequence.gradients(1e-5))
    iec = library.iec_pns(gradients, 1e-5, reach_m=0.3)["total"].max()
    safe = library.safe_pns(gradients, 1e-5, dict.fromkeys("xyz", library.SafeAxis(**AXIS)))  # ty: ignore[invalid-argument-type]
    assert report["iec_60601_2_33"]["largest_percent_of_limit"] == pytest.approx(float(iec))
    assert report["safe"]["largest_percent_of_limit"] == pytest.approx(float(safe["total"].max()))
    assert report["rf"]["pulses"] == 8 and report["rf"]["b1rms_ut"] > 0
    assert "nothing here clears a sequence" in report["notice"]
    assert "not SAR" in report["rf"]["notice"]


def test_a_bad_coil_file_is_refused_before_the_run(tmp_path, caplog) -> None:
    wrong = {name: {**AXIS, "weights": [0.4, 0.4, 0.4]} for name in "xyz"}
    inputs = {
        "scan": {"kind": "sequence", "path": text(tmp_path, "scan.seq", _spin_echo())},
        "coil": {"kind": "json", "path": text(tmp_path, "coil.json", json.dumps(wrong))},
    }
    reads = {"sequence": "scan", "safe_hardware": "coil"}
    done = analyse(tmp_path, inputs, [{"name": "sequence_safety", "reads": reads}])
    assert done.code == 2 and "sum to 1" in caplog.text and not done.root.exists()


def test_a_multiband_pulse_has_the_flip_angle_of_each_band(tmp_path) -> None:
    options = {"kind": "small_tip", "flip_deg": 10, "samples": 200, "duration_ms": 4, "tbw": 4}
    bands = {"multiband": {"offsets_hz": [-3000, 3000], "phases": "zero"}}
    steps = [
        {"name": "rf_design", "id": "one", "options": options},
        {"name": "rf_design", "id": "two", "options": {**options, **bands}},
    ]
    done = analyse(tmp_path, {}, steps)
    assert done.code == 0
    pulse = np.load(done.path("one.pulse", ".npz"))
    flip = 360 * abs(pulse["rf_hz"].sum()) * float(pulse["dt_s"])
    assert flip == pytest.approx(10, rel=0.03)
    one, two = done.json("one.report"), done.json("two.report")
    assert two["peak_hz"] == pytest.approx(2 * one["peak_hz"], rel=0.02)
    assert two["rf"]["energy_ut2_s"] == pytest.approx(2 * one["rf"]["energy_ut2_s"], rel=0.05)
    assert "nothing here clears" in one["notice"]
