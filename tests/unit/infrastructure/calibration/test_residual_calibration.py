"""Stage A residual calibration artifact: key, path, save/load checks (SPEC_PHASE6_STAGE_A §8)."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramr.infrastructure.calibration.residual_calibration import (
    UNIT_PART,
    CalibrationKey,
    calibration_pass_settings,
    calibration_path,
    checkpoint_sha256,
    load_residual_calibration,
    read_residual_calibration,
    save_residual_calibration,
)
from spectramr.infrastructure.calibration.residual_calibration_fit import fit_residual_calibration
from tests.utils.manifest_v1 import build_npy_manifest

SHA = "ab" * 32
EDGES = (1, 2, 4)


def _key(**changes) -> CalibrationKey:
    base = {
        "checkpoint_sha256": SHA,
        "horizon": 8,
        "contrasts": ("T1", "T2"),
        "accelerations": (4.0, 8.0),
        "gap_edges": EDGES,
        "num_coils": 4,
        "coil_basis": "raw",
        "gate_tau": 1.0,
        "mask_family": "equispaced",
        "matrix_size": (128, 128),
    }
    return CalibrationKey(**{**base, **changes})


def _sums(key: CalibrationKey) -> dict[str, float]:
    """A diagonal unit spread with ``cross = 2 unit`` and enough slices in every cell."""
    sums: dict[str, float] = {}
    for cell in key.cell_keys():
        own = "/".join(cell.split("/")[:2])
        sums.update({f"{cell}|cross": 2.0, f"{cell}|slices": 40.0, f"{cell}|ma": 1.0})
        sums.update({f"{cell}|mm": 1.0, f"{cell}|{UNIT_PART}{own}": 1.0})
    return sums


def _saved(tmp_path, key: CalibrationKey, name: str = "a.json"):
    groups = {f"sub-{i}": {k: v / 8 for k, v in _sums(key).items()} for i in range(8)}
    calibration = fit_residual_calibration(
        groups, key, calibration_index_path="cal.json", grouping_unit="subject"
    )
    return save_residual_calibration(calibration, tmp_path / name), calibration


def test_round_trip_and_path(tmp_path):
    ckpt = tmp_path / "checkpoints" / "best.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"weights")
    assert calibration_path(ckpt).name == "best.pt.residual_calibration.json"
    key = _key(checkpoint_sha256=checkpoint_sha256(ckpt))
    path, calibration = _saved(tmp_path, key)
    assert load_residual_calibration(path, key) == calibration
    reordered = _key(checkpoint_sha256=key.checkpoint_sha256, contrasts=("T2", "T1"))
    assert load_residual_calibration(path, reordered).key == key


def test_a_missing_artifact_names_the_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="spectramr infer --calibrate-residual"):
        load_residual_calibration(tmp_path / "x.residual_calibration.json", _key())


_MISMATCH = {
    "checkpoint_sha256": "cd" * 32,
    "horizon": 16,
    "contrasts": ("T1",),
    "accelerations": (4.0,),
    "gap_edges": (1, 3),
    "num_coils": 8,
    "coil_basis": "whitened",
    "gate_tau": 2.0,
    "mask_family": "random",
    "matrix_size": (256, 256),
}


def test_the_mismatch_table_covers_every_key_field():
    assert set(_MISMATCH) == {f.name for f in dataclasses.fields(CalibrationKey)}


@pytest.mark.parametrize("field", sorted(_MISMATCH))
def test_each_key_field_mismatch_raises_naming_it(tmp_path, field):
    path, _ = _saved(tmp_path, _key())
    with pytest.raises(ValueError, match=f"fitted for {field}="):
        load_residual_calibration(path, _key(**{field: _MISMATCH[field]}))


def test_a_changed_checkpoint_is_refused(tmp_path):
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"old")
    path, _ = _saved(tmp_path, _key(checkpoint_sha256=checkpoint_sha256(ckpt)))
    ckpt.write_bytes(b"new")
    with pytest.raises(ValueError, match="checkpoint changed since calibration"):
        load_residual_calibration(path, _key(checkpoint_sha256=checkpoint_sha256(ckpt)))


def test_a_tampered_artifact_is_refused(tmp_path):
    path, _ = _saved(tmp_path, _key())
    payload = json.loads(path.read_text())
    del payload["kappa_se"]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="artifact fields"):
        load_residual_calibration(path, _key())


@pytest.mark.parametrize("edit", ["drop", "negative", "nan"])
def test_a_kappa_table_that_is_incomplete_or_invalid_is_refused(tmp_path, edit):
    key = _key()
    path, _ = _saved(tmp_path, key)
    payload = json.loads(path.read_text())
    first = key.cell_keys()[0]
    if edit == "drop":
        del payload["kappa"][first]
    else:
        payload["kappa"][first] = -1.0 if edit == "negative" else float("nan")
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=r"every open cell|finite >= 0"):
        load_residual_calibration(path, key)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("checkpoint_sha256", "ABC"),
        ("horizon", 0),
        ("contrasts", ("FLAIR",)),
        ("contrasts", (1,)),
        ("contrasts", ()),
        ("accelerations", (0.0,)),
        ("gap_edges", (2, 1)),
        ("num_coils", 0),
        ("coil_basis", "sense"),
        ("gate_tau", float("nan")),
        ("gate_tau", True),
        ("mask_family", ""),
        ("matrix_size", (128,)),
        ("matrix_size", (0, 128)),
    ],
)
def test_an_invalid_key_raises(field, value):
    with pytest.raises(ValueError):
        _key(**{field: value})


def test_the_pass_refuses_without_a_calibration_split():
    settings = SimpleNamespace(data=SimpleNamespace(source=SimpleNamespace()))
    with pytest.raises(ValueError, match="calibration_index_path"):
        calibration_pass_settings(settings)


def _manifests(tmp_path, calibration_subject: str):
    from spectramr.data.index.path_resolver import PathResolver

    paths = {
        key: str(build_npy_manifest(tmp_path / key, subjects=1, per_subject=1, start=n))
        for key, n in (
            ("index_path", 1),
            ("validation_index_path", 2),
            ("test_index_path", 3),
            ("calibration_index_path", int(calibration_subject[-2:])),
        )
    }
    root = Path(PathResolver.resolve(".", must_exist=False))
    return paths, "./" + os.path.relpath(paths["validation_index_path"], root)


def test_the_pass_refuses_a_calibration_manifest_that_shares_a_subject(tmp_path):
    """The planted violation: a './'-relative spelling of the validation manifest passes the
    schema's string comparison but is the same file."""
    paths, relative = _manifests(tmp_path, "sub-09")
    source = SimpleNamespace(**{**paths, "calibration_index_path": relative})
    # message now comes from verified_calibration_split (split_guard), on purpose
    with pytest.raises(ValueError, match="share 1 identities"):
        calibration_pass_settings(SimpleNamespace(data=SimpleNamespace(dataset_type="fastmri", source=source)))


def test_the_pass_refuses_an_unverifiable_split(tmp_path):
    paths, _ = _manifests(tmp_path, "sub-09")
    source = SimpleNamespace(**{**paths, "calibration_index_path": str(tmp_path / "absent.json")})
    with pytest.raises(ValueError, match="cannot be verified"):
        calibration_pass_settings(SimpleNamespace(data=SimpleNamespace(dataset_type="fastmri", source=source)))


def test_the_pass_validates_on_the_calibration_split_once_it_is_disjoint(tmp_path, monkeypatch):
    from spectramr.infrastructure.builders.directors import test_split

    paths, _ = _manifests(tmp_path, "sub-09")
    pairing = SimpleNamespace(contrasts=["T1", "T2"])
    settings = SimpleNamespace(
        data=SimpleNamespace(dataset_type="fastmri", source=SimpleNamespace(**paths), pairing=pairing)
    )
    monkeypatch.setattr(test_split, "config_for_calibration_split", lambda s: ("split", s))
    assert calibration_pass_settings(settings) == ("split", settings)


@pytest.mark.parametrize("contrasts", [None, [], ["T1", "FLAIR"]])
def test_the_pass_refuses_contrasts_it_cannot_key(tmp_path, contrasts):
    """FLAIR (two repetitions) or no declaration: refused before the split is built."""
    paths, _ = _manifests(tmp_path, "sub-09")
    pairing = SimpleNamespace(contrasts=contrasts)
    settings = SimpleNamespace(
        data=SimpleNamespace(dataset_type="fastmri", source=SimpleNamespace(**paths), pairing=pairing)
    )
    with pytest.raises(ValueError, match=r"declare data\.pairing\.contrasts: \[T1, T2\]"):
        calibration_pass_settings(settings)


def test_the_artifact_is_replaced_atomically(tmp_path, monkeypatch):
    """PLANTED: a write that dies midway leaves the previous artifact whole and no temp file."""
    import os

    path, calibration = _saved(tmp_path, _key())
    before = path.read_text()

    def _die(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _die)
    import dataclasses

    refit = dataclasses.replace(calibration, calibration_index_path="other.json")
    with pytest.raises(OSError, match="disk full"):
        save_residual_calibration(refit, path)
    assert path.read_text() == before
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


@pytest.mark.parametrize("text", ['{"version": 4, "key": {', "[]", '{"version": 4}'])
def test_a_damaged_artifact_is_unreadable_not_partial(tmp_path, text):
    path = tmp_path / "x.residual_calibration.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="--calibrate-residual"):
        read_residual_calibration(path)
