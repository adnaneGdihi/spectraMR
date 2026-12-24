"""The run-record translator (``scripts/migrations/translate_retired_names.py``).

A record written from retired spellings is rewritten in ``_declared`` only: the resolved
dump the checkpoint fingerprint hashes stays byte-identical, a second pass is a no-op and
a rebuild that moves anything else refuses the record.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[3]
_DIR = _ROOT / "scripts" / "migrations"
_FIXTURE = _ROOT / "tests" / "_fixtures" / "minimal_settings" / "gan.yaml"


@pytest.fixture(scope="module")
def tr():
    sys.path.insert(0, str(_DIR))
    spec = importlib.util.spec_from_file_location(
        "_translate_retired", _DIR / "translate_retired_names.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _hashed(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if not k.startswith("_")}


@pytest.fixture
def record(tmp_path: Path) -> Path:
    """A real record written from an arm that declares two retired spellings of one loss.

    The weights agree: two spellings at different weights are refused at load.
    """
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config

    raw = yaml.safe_load(_FIXTURE.read_text())
    raw["losses"]["image_losses"] = [
        {"name": "mse", "weight": 1.0, "enabled": True},
        {"name": "MSE", "weight": 1.0, "enabled": True},
    ]
    raw["metrics"] = {"compute": ["peak_snr"]}
    raw["optimization"]["lr_scheduler_strategy"] = "cosine"
    raw["optimization"].pop("scheduler")
    arm = tmp_path / "arm.yaml"
    arm.write_text(yaml.safe_dump(raw))
    run = tmp_path / "run"
    run.mkdir()
    write_resolved_config(run, TrainingSettings.from_yaml(str(arm)))
    return run / "resolved_config.json"


def _clear_everything(tr, monkeypatch) -> None:
    """Mark every pair cleared, so the rewrite path itself is exercised."""
    table = tr.load_table()
    for spec in table["surfaces"].values():
        spec["cleared"] = dict.fromkeys(spec["translate"], "test")
    monkeypatch.setattr(tr, "load_table", lambda: table)


def test_rewrites_declared_and_leaves_the_hashed_dump(tr, record: Path, monkeypatch) -> None:
    from spectramr.infrastructure.logging.provenance import config_fingerprint

    _clear_everything(tr, monkeypatch)
    before = json.loads(record.read_text())
    assert tr.main([str(record.parent), "--apply"]) == 0
    after = json.loads(record.read_text())
    assert _hashed(after) == _hashed(before)
    assert config_fingerprint(_hashed(after)) == config_fingerprint(_hashed(before))
    declared = after["_declared"]
    assert [x["name"] for x in declared["losses"]["image_losses"]] == ["l2", "l2"]
    assert declared["metrics"]["compute"] == ["psnr"]
    assert declared["optimization"]["lr_scheduler_strategy"] == "cosine_annealing"
    assert declared["training"]["strategy_class"] == "gan"
    changes = after[tr.RECORD_KEY]["changes"]
    assert {(c["from"], c["to"]) for c in changes} >= {
        ("mse", "l2"),
        ("MSE", "l2"),
        ("peak_snr", "psnr"),
    }
    assert all(c["kind"] in ("raw", "canonicalised") for c in changes)


def test_raw_rewrite_of_an_uncleared_pair_is_left(tr, record: Path, capsys) -> None:
    """Metric names reach settings as declared, so peak_snr -> psnr waits for its review."""
    assert tr.main([str(record.parent), "--apply"]) == 0
    declared = json.loads(record.read_text())["_declared"]
    assert declared["metrics"]["compute"] == ["peak_snr"]
    assert [x["name"] for x in declared["losses"]["image_losses"]] == ["l2", "l2"]  # cleared
    assert declared["optimization"]["lr_scheduler_strategy"] == "cosine_annealing"  # cleared
    assert "raw, pair not cleared" in capsys.readouterr().out


def test_dry_run_writes_nothing_and_second_pass_is_a_noop(tr, record: Path, capsys) -> None:
    original = record.read_bytes()
    assert tr.main([str(record.parent)]) == 0
    assert record.read_bytes() == original
    assert tr.main([str(record.parent), "--apply"]) == 0
    rewritten = record.read_bytes()
    capsys.readouterr()
    assert tr.main([str(record.parent), "--apply"]) == 0
    assert record.read_bytes() == rewritten
    assert "already canonical" in capsys.readouterr().out


def test_unknown_spelling_is_left_and_reported(tr, record: Path, capsys) -> None:
    payload = json.loads(record.read_text())
    payload["_declared"]["validation"] = {"scoring": {"compute": ["val_loss"]}}
    record.write_text(json.dumps(payload))
    tr.main([str(record.parent)])
    assert "not a snapshot name" in capsys.readouterr().out


def test_a_rebuild_that_moves_another_field_is_refused(tr, record: Path, monkeypatch) -> None:
    real = tr._rebuild
    calls = []

    def drifting(payload):
        dump = real(payload)
        calls.append(1)
        if len(calls) == 2:
            dump["training"]["epochs"] = 999
        return dump

    monkeypatch.setattr(tr, "_rebuild", drifting)
    original = record.read_bytes()
    assert tr.main([str(record.parent), "--apply"]) == 1
    assert record.read_bytes() == original


def test_a_record_without_declared_is_skipped(tr, tmp_path: Path) -> None:
    (tmp_path / "resolved_config.json").write_text(json.dumps({"model": {"model_type": "x"}}))
    assert tr.main([str(tmp_path), "--apply"]) == 0


def test_a_root_that_is_not_a_directory_exits_2(tr, tmp_path: Path) -> None:
    assert tr.main([str(tmp_path / "missing")]) == 2


def test_a_rewrite_that_flips_the_output_domain_is_refused(tr, record: Path, monkeypatch) -> None:
    """The neutrality check compares the resolved output domain, not only classes."""
    import _one_name_verify as verify

    _clear_everything(tr, monkeypatch)
    real = verify.built
    calls = []

    def flipping(settings):
        out = real(settings)
        calls.append(1)
        if len(calls) == 2:
            out["output_domain"] = (
                ["kspace", 4] if out["output_domain"][0] == "image" else ["image", 4]
            )
        return out

    monkeypatch.setattr(verify, "built", flipping)
    original = record.read_bytes()
    assert tr.main([str(record.parent), "--apply"]) == 1
    assert record.read_bytes() == original


def test_a_record_whose_alias_was_deleted_is_still_translated(tr, record: Path) -> None:
    """After phase 5 the pre-change record does not load; a table-proven pair still applies."""
    payload = json.loads(record.read_text())
    payload["_declared"].setdefault("optimization", {})["optimizer"] = {"type": "adam_w"}
    record.write_text(json.dumps(payload))
    assert tr.main([str(record.parent), "--apply"]) == 0
    after = json.loads(record.read_text())
    assert after["_declared"]["optimization"]["optimizer"]["type"] == "adamw"
    kinds = {c["path"]: c["kind"] for c in after[tr.RECORD_KEY]["changes"]}
    assert kinds["optimization.optimizer.type"] == "table-proven"
    assert after["_declared"]["metrics"]["compute"] == ["peak_snr"]  # uncleared raw: left
