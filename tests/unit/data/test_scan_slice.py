"""What a session file must hold to be fitted, and how its lines are matched to a sequence."""

from __future__ import annotations

import shutil
from typing import Any

import h5py
import pytest
import torch

from spectramr.data.scan_slice import read_scan_slice
from tests.unit.infrastructure.physics._small_scanner import FIELD_T, N
from tests.unit.pipelines.test_fit_scanner import SETTINGS, session


def test_the_lines_are_those_of_the_stored_kspace(tmp_path):
    held = read_scan_slice(
        session(tmp_path), 0, {}, shots=2, dwell_us=20.0, device=torch.device("cpu")
    )
    assert held.names == list(SETTINGS) and held.matrix == (N, N)
    for scan, (rows, _), note in zip(held.scans, held.places, held.record, strict=True):
        assert sorted(rows.tolist()) == list(range(N))
        assert torch.cat(scan.groups).tolist() == list(range(N)) and len(scan.groups) == 2
        # The strongest line passes through the centre of k-space.
        assert int(scan.kspace.abs().sum((0, 2)).argmax()) == int(scan.reads.ky.abs().argmin())
        assert note["noise_from"] == "session file" and "rebuilt" in note["sequence"]


def test_what_a_session_must_state_and_hold(tmp_path):
    cpu, path = torch.device("cpu"), session(tmp_path)
    options: dict[str, Any] = {"shots": 2, "dwell_us": 20.0, "device": cpu}
    with pytest.raises(ValueError, match="no settings are given for"):
        read_scan_slice(path, 0, {}, settings={"se": {}}, **options)
    two = tmp_path / "two.h5"
    shutil.copy(path, two)
    with h5py.File(two, "r+") as f:
        f["contrasts/gre/coil_maps"] = (
            f["coil_maps/data"][()] * 0.5 if "coil_maps/data" in f else f["coil_maps"][()] * 0.5
        )
    with pytest.raises(ValueError, match="different coil maps"):
        read_scan_slice(two, 0, {}, **options)


def test_the_chemical_shift_is_no_field_error(tmp_path):
    path = session(tmp_path)
    options: dict[str, Any] = {"shots": 2, "dwell_us": 20.0, "device": torch.device("cpu")}
    before = read_scan_slice(path, 0, {}, **options)
    with h5py.File(path, "r+") as f:
        f["object/ppm"] = torch.full((1, N, N), -3.4).numpy()
    after = read_scan_slice(path, 0, {}, **options)
    torch.testing.assert_close(after.body.b0_hz, before.body.b0_hz)
    assert before.body.shift_hz is None
    assert after.body.shift_hz.mean().item() == pytest.approx(-3.4 * 42.577 * FIELD_T, rel=1e-3)


def test_a_full_mask_does_not_tell_rows_from_columns(tmp_path):
    path = session(tmp_path)
    options: dict[str, Any] = {"shots": 2, "dwell_us": 20.0, "device": torch.device("cpu")}
    with h5py.File(path, "r+") as f:
        del f["contrasts/se"].attrs["phase_encode_axis"]
    with pytest.raises(ValueError, match="contrast se: every sample is measured"):
        read_scan_slice(path, 0, {}, **options)
    assert read_scan_slice(path, 0, {}, contrasts=["gre"], **options).lines == -2


def test_coil_maps_are_estimated_where_the_file_asks(tmp_path):
    path = session(tmp_path)
    options: dict[str, Any] = {"shots": 2, "dwell_us": 20.0, "device": torch.device("cpu")}
    with h5py.File(path, "r+") as f:
        del f["coil_maps"]
    with pytest.raises(ValueError, match="does not ask for them to be estimated"):
        read_scan_slice(path, 0, {}, **options)
