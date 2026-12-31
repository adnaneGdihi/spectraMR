"""The noise of a set of raw scans: which scans count, and one vote per person. Synthetic files."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch

from spectramr.data.readers import RawRecord

FOLDER = Path(__file__).resolve().parents[3] / "scripts" / "data" / "scanner_twin"
SPEC = importlib.util.spec_from_file_location(
    "measure_low_field_noise", FOLDER / "measure_low_field_noise.py"
)
assert SPEC is not None and SPEC.loader is not None
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)


def test_the_records_weightings():
    names = ("T1w_TSE_Lab1", "IR_T1w_R1", "T1w_IR_TSE_R1_Lab2", "3T_T1w_TSE", "T2_3_4_0_Lab2")
    assert [script.weighting(n) for n in names] == [
        "PDw", "IR-T1w", "IR-T1w", "3T-like T1w", "T2w",
    ]  # fmt: skip


def test_a_person_with_many_scans_has_one_vote():
    scans = [("a", {"variance": 1.0, "row": [1.0, 0.1]})] * 5
    scans += [
        ("b", {"variance": 3.0, "row": [1.0, 0.3]}),
        ("c", {"variance": 4.0, "row": [1, 0.5]}),
    ]
    out = script.over_people(scans)
    assert (out["people"], out["scans"]) == (3, 7)
    assert out["variance"] == 3.0 and out["row"] == [1.0, 0.3]


def test_a_scan_that_skipped_lines_is_left_out(tmp_path, monkeypatch):
    """Two people; the uncorrected twin of the second lacks half of the lines."""
    e2, e1 = (v.ravel() for v in np.mgrid[:38, :136])
    g = torch.Generator().manual_seed(2)
    noise = torch.complex(*(torch.randn(len(e1), 1, 150, generator=g) for _ in range(2)))
    records = {}
    for person, step in (("01", 1), ("02", 2)):
        for side in ("noise_corr_on", "noise_corr_off"):
            path = tmp_path / "g/g" / side / person / "T2w_TSE.h5"
            path.parent.mkdir(parents=True)
            h5py.File(path, "w").close()
            keep = slice(None) if side.endswith("on") else slice(0, script._LINES, step)
            attrs: Any = {"kspace_encode_step_1": e1[keep], "kspace_encode_step_2": e2[keep]}
            records[path] = RawRecord(array=noise[keep], attrs=attrs)
    monkeypatch.setattr(script, "read_scan", lambda scan: records[scan.path])
    out = script.main(["--root", str(tmp_path), "--out", str(tmp_path / "n.json")])
    measured = json.loads(out.read_text())
    assert set(measured) == {"T2w"}
    assert measured["T2w"]["people"] == 1
    # Noise alone: the level is the mean of a Rayleigh magnitude, sqrt(pi / 2) SDs.
    assert measured["T2w"]["variance"] == pytest.approx(2 / np.pi, rel=0.05)
