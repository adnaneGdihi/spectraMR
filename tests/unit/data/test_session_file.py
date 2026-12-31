"""The session layout: what is written is read back, and what it does not know raises."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from spectramr.data.session_faults import Faults
from spectramr.data.session_file import (
    ContrastScan,
    SessionFile,
    is_session_file,
    write_session_file,
)
from tests.unit.data._session_files import SIDE, SLICES, STATED, maps, record, scan
from tests.utils import h5_fixture as h5fx


def test_a_session_comes_back_as_written(tmp_path) -> None:
    faults = Faults(("motion", "noise"), torch.tensor([0.3, 0.0]), torch.tensor([True, False]))
    t1 = torch.rand(SLICES, SIDE, SIDE)
    motion = torch.rand(SLICES, 3)
    given = record(
        faults=faults, anatomy="brain", object_maps={"t1_ms": t1}, scanner_errors={"motion": motion}
    )
    file = SessionFile(write_session_file(tmp_path / "a.h5", given))
    assert is_session_file(file.path)
    assert (file.subject, file.origin, file.anatomy, file.slices) == ("p1", "measured", "brain", 2)
    assert file.names == list(given.contrasts) == file.scanned
    assert torch.equal(file.plane("contrasts/t1w/kspace", 1), given.contrasts["t1w"].kspace[1])
    assert torch.equal(file.plane("object/t1_ms", 0), t1[0])
    assert torch.equal(file.plane("scanner_errors/motion", 1), motion[1])
    assert torch.allclose(file.coil_maps(file.maps_key("t1w"), 0), maps(), atol=1e-6)
    assert file.stated["t1w"] == {**STATED, "voxel_mm": (7.0, 7.0, 5.0)}
    back = file.faults
    assert back.names == faults.names
    assert torch.equal(back.strength, faults.strength) and torch.equal(back.known, faults.known)


def test_what_is_left_out_is_unknown_and_not_zero(tmp_path) -> None:
    contrasts = {"t1w": scan(), "t2w": ContrastScan({"TR_ms": 4000.0})}
    file = SessionFile(
        write_session_file(tmp_path / "a.h5", record(contrasts=contrasts, coil_maps=None))
    )
    assert file.faults is None and file.anatomy is None
    assert file.plane("object/t1_ms", 0) is None and file.maps_key("t1w") is None
    assert file.names == ["t1w", "t2w"] and file.scanned == ["t1w"]
    assert file.stated["t2w"] == {"TR_ms": 4000.0}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"origin": "guessed"}, "origin 'guessed'"),
        ({"object_maps": {"t3_ms": torch.zeros(SLICES, SIDE, SIDE)}}, "unknown"),
        ({"object_maps": {"t1_ms": torch.zeros(SLICES, 8, 8)}}, "beside a k-space"),
        ({"contrasts": {"t1w": scan(TR_s=1.0)}}, "unknown"),
        ({"contrasts": {"t1w": scan(TR_ms=float("nan"))}}, "TR_ms is"),
        ({"contrasts": {"t1w": ContrastScan(STATED)}}, "no contrast holds a kspace"),
        ({"contrasts": {"t1w": dataclasses.replace(scan(), mask=None)}}, "without kspace and mask"),
    ],
)
def test_a_wrong_record_raises_and_leaves_no_file(tmp_path, change, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        write_session_file(tmp_path / "a.h5", record(**change))
    assert not list(tmp_path.iterdir())


def test_a_file_is_not_written_over_and_another_hdf5_is_not_a_session(tmp_path) -> None:
    path = write_session_file(tmp_path / "a.h5", record())
    with pytest.raises(FileExistsError, match="not written over"):
        write_session_file(path, record())
    with h5fx.File(tmp_path / "b.h5", "w") as f:
        f["kspace"] = [0.0]
    assert not is_session_file(tmp_path / "b.h5") and not is_session_file(tmp_path / "c.h5")
    with pytest.raises(ValueError, match="not a spectramr_session file"):
        SessionFile(tmp_path / "b.h5")


def test_a_root_attribute_of_an_unread_type_is_not_a_session(tmp_path, monkeypatch, caplog) -> None:
    from spectramr.data import session_file as module

    path = write_session_file(tmp_path / "a.h5", record())

    def refuses(*_):
        raise NotImplementedError("attribute of an enum type")

    monkeypatch.setattr(module, "read_attrs", refuses)
    with caplog.at_level("INFO"):
        assert not is_session_file(path)
    assert "enum type" in caplog.text


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"TR_ms": 0.0}, "TR_ms is"),
        ({"field_t": -3.0}, "field_t is"),
        ({"voxel_mm": [7.0, 0.0, 5.0]}, "voxel_mm is"),
        ({"noise_sd": -1.0}, "noise_sd is"),
        ({"phase_encode_axis": 1.0}, "phase_encode_axis is"),
    ],
)
def test_a_value_no_scan_has_is_refused(tmp_path, change, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        write_session_file(tmp_path / "a.h5", record(contrasts={"t1w": scan(**change)}))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"kspace": scan().kspace * float("nan")}, "not finite"),
        ({"mask": scan().mask * 255}, "other than 0 and 1"),
    ],
)
def test_what_is_no_measurement_is_refused_when_read(tmp_path, change, reason) -> None:
    wrong = dataclasses.replace(scan(), **change)
    path = write_session_file(tmp_path / "a.h5", record(contrasts={"t1w": wrong}))
    with pytest.raises(ValueError, match=reason):
        SessionFile(path).plane(f"contrasts/t1w/{next(iter(change))}", 0)
