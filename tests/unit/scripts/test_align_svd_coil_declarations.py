"""Tests for the svd coil-declaration migrator (``scripts/migrations/align_svd_coil_declarations.py``)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "migrations"
    / "align_svd_coil_declarations.py"
)
_ARM = (
    Path(__file__).resolve().parents[3]
    / "experiments/inprogress/novel_2026/breakthrough_galois_qsm.yaml"
)


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("_align_svd_mig", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _stale_arm(tmp_path: Path, *, k: int = 1) -> Path:
    """The galois arm as PR #3653 found it: svd declared, block resolves to rss."""
    raw = yaml.safe_load(_ARM.read_text(encoding="utf-8"))
    raw["data"]["coils"] = {"processing_mode": "svd", "num_virtual_coils": k}
    raw["physics"] = {
        "coil_processing": {
            "compression": {"method": "none"},
            "combine": {"method": "rss"},
            "output": {"domain": "kspace", "channels": "real_interleaved"},
        }
    }
    path = tmp_path / "stale.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_drop_removes_the_stale_block_and_the_loader_derives_svd(mig, tmp_path):
    from spectramr.config.settings import TrainingSettings

    path = _stale_arm(tmp_path, k=8)
    assert mig.migrate_file(path, "drop-stale-block", apply=True) == "OK"
    assert "physics" not in yaml.safe_load(path.read_text(encoding="utf-8"))
    cp = TrainingSettings.from_yaml(str(path)).physics.coil_processing
    assert (cp.compression.method, cp.compression.num_virtual_coils) == ("svd", 8)
    assert (cp.combine.method, cp.output.domain, cp.output.channels) == (
        "none",
        "kspace",
        "real_interleaved",
    )


def test_dry_run_leaves_the_file_untouched(mig, tmp_path):
    path = _stale_arm(tmp_path)
    before = path.read_text(encoding="utf-8")
    assert mig.migrate_file(path, "drop-stale-block", apply=False) == "OK"
    assert path.read_text(encoding="utf-8") == before


def test_drop_refuses_a_block_that_holds_more_than_coil_processing(mig, tmp_path):
    raw = yaml.safe_load(_ARM.read_text(encoding="utf-8"))
    raw["data"]["coils"] = {"processing_mode": "svd", "num_virtual_coils": 1}
    raw["physics"] = {
        "coil_processing": {"compression": {"method": "none"}, "combine": {"method": "rss"}},
        "digital_twin": {"enabled": False},
    }
    path = tmp_path / "other_keys.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    assert mig.migrate_file(path, "drop-stale-block", apply=True) == "MISS"
    assert path.read_text(encoding="utf-8") == before


def test_drop_refuses_a_block_that_already_compresses(mig, tmp_path):
    raw = yaml.safe_load(_ARM.read_text(encoding="utf-8"))
    raw["data"]["coils"] = {"processing_mode": "svd", "num_virtual_coils": 1}
    raw["physics"] = {"coil_processing": {"compression": {"method": "svd", "num_virtual_coils": 1}}}
    path = tmp_path / "already_svd.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    assert mig.migrate_file(path, "drop-stale-block", apply=True) == "MISS"


def test_declare_aligns_none_to_the_svd_block_without_changing_resolved_settings(mig, tmp_path):
    raw = yaml.safe_load(_ARM.read_text(encoding="utf-8"))
    raw["data"]["coils"] = {"processing_mode": "none", "num_virtual_coils": 1}
    raw["physics"] = {
        "coil_processing": {
            "compression": {"method": "svd", "num_virtual_coils": 1},
            "combine": {"method": "none"},
            "output": {"domain": "kspace", "channels": "real_interleaved"},
        }
    }
    path = tmp_path / "vf_like.yaml"
    path.write_text(
        "data:\n  coils:\n    processing_mode: none\n    num_virtual_coils: 1\n"
        + yaml.safe_dump({k: v for k, v in raw.items() if k != "data"}, sort_keys=False),
        encoding="utf-8",
    )
    assert mig.migrate_file(path, "declare-svd-mode", apply=True) == "OK"
    assert "processing_mode: svd" in path.read_text(encoding="utf-8")


def test_declare_rolls_back_when_the_resolved_settings_would_move(mig, tmp_path, monkeypatch):
    path = _stale_arm(tmp_path)
    before = path.read_text(encoding="utf-8")
    states = iter([{"before": 1}, {"after": 2}])
    monkeypatch.setattr(mig, "_resolved", lambda p: next(states))
    raw = yaml.safe_load(before)
    raw["data"]["coils"]["processing_mode"] = "none"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    original = path.read_text(encoding="utf-8")
    assert mig.migrate_file(path, "declare-svd-mode", apply=True) == "ROLLBACK"
    assert path.read_text(encoding="utf-8") == original
