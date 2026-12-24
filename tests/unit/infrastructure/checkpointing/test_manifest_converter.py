"""SPEC-LIFECYCLE-001 I3: the schema 1 -> 2 converter (plants flipped, plus the crash and refusal paths)."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing import manifest_converter as mc
from spectramr.infrastructure.checkpointing.codecs._registry import codec_for
from spectramr.infrastructure.checkpointing.manifest import DEFAULTED, require_manifest
from spectramr.infrastructure.checkpointing.migration import journal_v2
from spectramr.infrastructure.checkpointing.migration.commit import (
    seal,
    sha256_of,
    stage_and_verify,
)
from spectramr.infrastructure.checkpointing.migration.journal import JournalError
from spectramr.infrastructure.checkpointing.migration.to_v2 import (
    read_facts,
    read_raw,
    upgrade_state,
)
from spectramr.infrastructure.checkpointing.payload import CONVERTER_V2, SchemaVersionError
from spectramr.infrastructure.checkpointing.select import CONVERSION_JOURNAL_V2, select
from tests.unit.infrastructure.checkpointing.conftest import make_run_state

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "checkpoints_v1"
PROVENANCE = {
    "run_id": "r1",
    "seed": 7,
    "git": {"sha": "a" * 40, "dirty": False},
    "env": {"torch": {"version": "2.0"}},
}


def write_v1(path: Path, *, fingerprint: str | None = "cafe", **meta: object) -> Path:
    """A schema-1 file as the previous build wrote it: top-level fingerprint, no manifest."""
    state = make_run_state(path.suffix.removeprefix("."))
    old = {k: v for k, v in state["meta"].items() if k != "manifest"}
    state["meta"] = {
        **old,
        "schema_version": 1,
        "config_fingerprint": fingerprint,
        "git_sha": None,
        **meta,
    }
    codec_for(path.suffix.removeprefix(".")).write(path, state)
    return path


def _run(
    tmp_path: Path,
    *,
    provenance: dict | None = None,
    files: tuple[str, ...] = ("step_00000004.pt",),
) -> Path:
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    record = PROVENANCE if provenance is None else provenance
    (run / "provenance.json").write_text(json.dumps(record))
    for name in files:
        write_v1(run / "checkpoints" / name)
    return run


def _tree(run: Path) -> dict[str, bytes | None]:
    return {
        str(p.relative_to(run)): p.read_bytes() if p.is_file() else None
        for p in sorted(run.rglob("*"))
    }


def test_report_is_a_frozen_dataclass() -> None:
    assert dataclasses.is_dataclass(mc.ConversionReport)
    assert mc.ConversionReport.__dataclass_params__.frozen


def test_current_state_fixture_is_schema_2() -> None:
    assert make_run_state("pt")["meta"]["schema_version"] == 2


def test_moves_fingerprint_into_run(tmp_path: Path) -> None:
    run = _run(tmp_path)
    report = mc.convert_v1_to_v2(run)
    assert report.converted
    meta = codecs.read(run / "checkpoints" / "step_00000004.pt")["meta"]
    assert meta["manifest"]["run"]["config_fingerprint"] == "cafe"
    assert "config_fingerprint" not in meta and "git_sha" not in meta


def test_recovers_run_facts_from_provenance_json(tmp_path: Path) -> None:
    report = mc.convert_v1_to_v2(_run(tmp_path))
    assert {"git_sha", "seed", "run_id", "library_versions"} <= set(report.recovered)


def test_stamps_defaulted_for_what_it_cannot_recover(tmp_path: Path) -> None:
    run = _run(tmp_path, provenance={})
    assert "git_sha" in mc.convert_v1_to_v2(run).defaulted
    manifest = codecs.read(run / "checkpoints" / "step_00000004.pt")["meta"]["manifest"]
    assert manifest["run"]["git_sha"] == DEFAULTED
    assert manifest["run"]["library_versions"]["torch"] == DEFAULTED
    # The writer's key (manifest.py), so a converted manifest names the CUDA build the same way.
    assert set(manifest["run"]["library_versions"]) == {
        "spectramr", "torch", "python", "cuda_compiled"
    }
    assert manifest["converted"]["from_schema"] == 1
    assert "git_sha" in manifest["converted"]["defaulted"]


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    run = _run(tmp_path)
    before = _tree(run)
    report = mc.convert_v1_to_v2(run, dry_run=True)
    assert report.converted and _tree(run) == before


def test_refuses_pre_1_0_files(tmp_path: Path) -> None:
    run = _run(tmp_path)
    (run / "checkpoints" / "checkpoint_best.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="convert_checkpoints_v1"):
        mc.convert_v1_to_v2(run)


def test_refuses_files_that_disagree_on_the_fingerprint(tmp_path: Path) -> None:
    run = _run(tmp_path)
    write_v1(run / "checkpoints" / "step_00000008.pt", fingerprint="beef")
    before = _tree(run)
    with pytest.raises(ValueError, match="config_fingerprint"):
        mc.convert_v1_to_v2(run)
    assert _tree(run) == before


def test_refuses_a_fingerprint_that_disagrees_with_provenance(tmp_path: Path) -> None:
    run = _run(tmp_path, provenance={**PROVENANCE, "config_sha256": "0000"})
    with pytest.raises(ValueError, match=r"provenance\.json"):
        mc.convert_v1_to_v2(run)


def test_a_later_launch_that_rewrote_provenance_json_does_not_hide_the_files_own_record(tmp_path: Path) -> None:
    run = _run(tmp_path, provenance={**PROVENANCE, "config_sha256": "0000"})
    (run / "provenance_run_r0.json").write_text(json.dumps({**PROVENANCE, "run_id": "r0", "config_sha256": "cafe"}))
    mc.convert_v1_to_v2(run)
    manifest = codecs.read(run / "checkpoints" / "step_00000004.pt")["meta"]["manifest"]
    assert manifest["run"]["run_id"] == "r0"


def test_refuses_unknown_meta_keys(tmp_path: Path) -> None:
    run = _run(tmp_path, files=())
    write_v1(run / "checkpoints" / "step_00000004.pt", surprise=1)
    with pytest.raises(ValueError, match="unknown meta key"):
        mc.convert_v1_to_v2(run)


def test_skips_files_already_at_version_2(tmp_path: Path) -> None:
    run = _run(tmp_path, files=())
    path = run / "checkpoints" / "step_00000004.pt"
    codecs.write(path, make_run_state("pt"))
    before = path.read_bytes()
    report = mc.convert_v1_to_v2(run)
    assert report.skipped == (path.name,) and not report.converted
    assert path.read_bytes() == before


def test_a_rerun_converts_nothing_and_changes_nothing(tmp_path: Path) -> None:
    run = _run(tmp_path)
    mc.convert_v1_to_v2(run)
    after = _tree(run)
    again = mc.convert_v1_to_v2(run)
    assert not again.converted and again.skipped and _tree(run) == after


def test_only_meta_changes_and_the_original_is_archived(tmp_path: Path) -> None:
    run = _run(tmp_path)
    path = run / "checkpoints" / "step_00000004.pt"
    old = codec_for("pt").read(path)
    original = path.read_bytes()
    mc.convert_v1_to_v2(run, archive=True)
    new = codecs.read(path)
    assert set(new) == set(old)
    assert (run / "checkpoints" / ".schema1" / path.name).read_bytes() == original
    assert not (run / "checkpoints" / ".convert_v1_staging").exists()


def test_originals_are_discarded_by_default(tmp_path: Path) -> None:
    run = _run(tmp_path)
    mc.convert_v1_to_v2(run)
    assert not (run / "checkpoints" / ".schema1").exists()


def test_a_crash_after_publishing_one_file_is_finished_by_a_rerun(
    tmp_path: Path, monkeypatch
) -> None:
    run = _run(tmp_path, files=("step_00000004.pt", "step_00000008.pt"))
    real = journal_v2.os.replace
    calls: list[str] = []

    def crash_on_second(src, dst):
        if Path(dst).parent.name == "checkpoints":  # a publish into place, not a staging write
            calls.append(str(dst))
            if len(calls) == 2:
                raise OSError("power loss")
        return real(src, dst)

    monkeypatch.setattr(journal_v2.os, "replace", crash_on_second)
    with pytest.raises(OSError, match="power loss"):
        mc.convert_v1_to_v2(run)
    monkeypatch.undo()
    ck = run / "checkpoints"
    assert (ck / CONVERSION_JOURNAL_V2).is_file()
    with pytest.raises(Exception, match=r"partial checkpoint conversion.*convert_checkpoints_v2"):
        select(run, "latest")
    report = mc.convert_v1_to_v2(run)
    assert len(report.converted) == 2 and not (ck / CONVERSION_JOURNAL_V2).exists()
    assert {codecs.read(p)["meta"]["schema_version"] for p in ck.glob("step_*.pt")} == {2}


def test_the_journal_never_overwrites_a_file_it_did_not_stage(tmp_path: Path) -> None:
    run = _run(tmp_path)
    ck = run / "checkpoints"
    path = ck / "step_00000004.pt"
    new, _, _ = upgrade_state(read_raw(path), read_facts(run), source="x")
    staged = stage_and_verify([(new, path)])
    steps = journal_v2.build_steps(staged, {path: sha256_of(path)}, seal(staged), ck, archive=True)
    journal_v2.write_journal(ck, steps)
    codecs.write(path, make_run_state("pt"))  # a resumed run wrote a schema-2 file meanwhile
    newer = path.read_bytes()
    with pytest.raises(JournalError, match="neither the schema-1 file"):
        journal_v2.run_journal(ck)
    assert path.read_bytes() == newer


@pytest.mark.parametrize("run_name", ["with_manifest_run", "no_manifest_run"])
def test_real_files_from_both_writers_refuse_then_convert(tmp_path: Path, run_name: str) -> None:
    run = tmp_path / run_name
    shutil.copytree(FIXTURES / run_name, run)
    path = run / "checkpoints" / "step_00000006.safetensors"
    with pytest.raises(SchemaVersionError, match=rf"python {CONVERTER_V2} {run}"):
        codecs.read(path)
    weights_before = codec_for("safetensors").read(path)["models"]
    mc.convert_v1_to_v2(run)
    state = codecs.read(path)
    manifest = require_manifest(state["meta"], context="resume")
    recorded = json.loads((run / "provenance.json").read_text())["config_sha256"]
    assert manifest["run"]["config_fingerprint"] == recorded
    assert set(state["models"]) == set(weights_before)
    if run_name == "with_manifest_run":  # its stage is unresolved and no config record is beside it
        assert manifest["lifecycle"]["stage"] == "unresolved"
        assert "lifecycle.stage" in manifest["converted"]["defaulted"]
    if run_name == "no_manifest_run":
        with pytest.raises(ValueError, match="converted checkpoint"):
            require_manifest(state["meta"], context="handoff")
        assert manifest["run"]["git_sha"] != DEFAULTED
        assert manifest["data"]["split_identity"] == DEFAULTED


def test_an_unresolved_stage_is_filled_from_the_launchs_own_resolved_config(tmp_path: Path) -> None:
    run = tmp_path / "run"
    shutil.copytree(FIXTURES / "with_manifest_run", run)
    path = run / "checkpoints" / "step_00000006.safetensors"
    run_id = json.loads((run / "provenance.json").read_text())["run_id"]
    (run / f"resolved_config_run_{run_id}.json").write_text(
        json.dumps({"training": {"strategy_class": "calibration"}})
    )
    mc.convert_v1_to_v2(run)
    stage = codecs.read(path)["meta"]["manifest"]["lifecycle"]["stage"]
    assert stage == "calibrate"
