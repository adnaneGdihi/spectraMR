"""Train-time parent stamps: fine-tune source and resumed file land in lifecycle.parents."""

import hashlib

import pytest
from torch import nn

from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing import parents as P
from tests.unit.infrastructure.checkpointing.conftest import capture_with
from tests.unit.infrastructure.checkpointing.test_frozen_guard import _pipeline, _valid_manifest


def _save(path, run_id: str, parents=()) -> None:
    manifest = _valid_manifest(None)
    manifest["run"]["run_id"] = run_id
    manifest["lifecycle"]["parents"] = list(parents)
    codecs.write(path, capture_with(_pipeline(nn.Linear(2, 2)), manifest=manifest))


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_finetune_parent_is_stamped_with_its_run_id_fingerprint_and_file_sha(tmp_path) -> None:
    parent = tmp_path / "p.pt"
    _save(parent, "run-p")
    out = P.stamp_parents(_valid_manifest(None), finetune=parent, resumed=None)
    assert out["lifecycle"]["parents"] == [
        {"run_id": "run-p", "config_fingerprint": "f", "file_sha256": _sha(parent)}
    ]


def test_a_root_run_has_no_parents() -> None:
    assert (
        P.stamp_parents(_valid_manifest(None), finetune=None, resumed=None)["lifecycle"]["parents"]
        == []
    )


def test_a_requeue_chain_keeps_the_same_parents_and_never_lists_the_resumed_file(tmp_path) -> None:
    origin = tmp_path / "o.pt"
    _save(origin, "run-o")
    stamped = P.stamp_parents(_valid_manifest(None), finetune=origin, resumed=None)
    lengths, previous = [], None
    for link in range(3):
        resumed = tmp_path / f"r{link}.pt"
        _save(resumed, f"run-{link}", stamped["lifecycle"]["parents"])
        stamped = P.stamp_parents(_valid_manifest(None), finetune=origin, resumed=resumed)
        shas = [p["file_sha256"] for p in stamped["lifecycle"]["parents"]]
        assert _sha(resumed) not in shas
        lengths.append(len(shas))
        previous = previous or shas
        assert shas == previous
    assert lengths == [1, 1, 1]


def test_resume_of_a_root_run_stays_a_root_run(tmp_path) -> None:
    resumed = tmp_path / "r.pt"
    _save(resumed, "run-r")
    out = P.stamp_parents(_valid_manifest(None), finetune=None, resumed=resumed)
    assert out["lifecycle"]["parents"] == []


def test_the_digest_is_computed_once_per_file(tmp_path, monkeypatch) -> None:
    parent = tmp_path / "p.pt"
    _save(parent, "run-p")
    P._read.cache_clear()
    calls = []
    real = hashlib.sha256
    monkeypatch.setattr(P.hashlib, "sha256", lambda *a: calls.append(1) or real(*a))
    for _ in range(3):
        P.stamp_parents(_valid_manifest(None), finetune=parent, resumed=None)
    assert len(calls) == 1


def test_a_missing_parent_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        P.stamp_parents(_valid_manifest(None), finetune=tmp_path / "nope.pt", resumed=None)


def test_a_manifest_without_lifecycle_is_returned_unchanged() -> None:
    assert P.stamp_parents(None, finetune=None, resumed=None) is None
    bare = {"run": {}, "data": {}}
    assert P.stamp_parents(bare, finetune=None, resumed=None) is bare


def test_parents_survive_the_capture_to_file_route(tmp_path) -> None:
    parent, child = tmp_path / "p.pt", tmp_path / "c.pt"
    _save(parent, "run-p")
    stamped = P.stamp_parents(_valid_manifest(None), finetune=parent, resumed=None)
    codecs.write(child, capture_with(_pipeline(nn.Linear(2, 2)), manifest=stamped))
    got = codecs.read(child)["meta"]["manifest"]["lifecycle"]["parents"]
    assert got[0]["file_sha256"] == _sha(parent)
