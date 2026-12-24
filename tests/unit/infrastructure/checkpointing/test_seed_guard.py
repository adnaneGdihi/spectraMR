from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.core.seeding import SEED_RULE_VERSION
from spectramr.infrastructure.checkpointing.seed_guard import (
    SeedRecordMissingError,
    SeedRuleMismatchError,
    check_seed_record,
)

_PATH = Path("run/ckpt.pt")


def _record(version: str, **migrated: bool) -> dict:
    return {"rule_version": version, "streams": {n: {"migrated": m} for n, m in migrated.items()}}


def test_a_matching_rule_version_passes():
    check_seed_record({"seeds": _record(SEED_RULE_VERSION)}, _PATH)


def test_a_missing_record_is_refused():
    with pytest.raises(SeedRecordMissingError, match=r"ckpt\.pt.*meta\.seeds"):
        check_seed_record({}, _PATH)


def test_a_1_b1_record_is_refused_by_a_1_b2_run(monkeypatch):
    monkeypatch.setattr(
        "spectramr.infrastructure.checkpointing.seed_guard.SEED_RULE_VERSION", "1.b2"
    )
    record = _record("1.b1", mask=False, split=True)
    with pytest.raises(SeedRuleMismatchError) as err:
        check_seed_record({"seeds": record}, _PATH)
    text = str(err.value)
    assert "ckpt.pt" in text and "'1.b1'" in text and "'1.b2'" in text and "mask" in text


def test_validate_only_passes_a_missing_record_with_one_warning(caplog):
    with caplog.at_level("WARNING"):
        check_seed_record({}, _PATH, validate_only=True)
    [rec] = caplog.records
    assert "ckpt.pt" in rec.getMessage() and "not restored" in rec.getMessage()


def test_validate_only_passes_another_rule_version_with_one_warning(monkeypatch, caplog):
    monkeypatch.setattr(
        "spectramr.infrastructure.checkpointing.seed_guard.SEED_RULE_VERSION", "1.b2"
    )
    with caplog.at_level("WARNING"):
        check_seed_record({"seeds": _record("1.b1", mask=False)}, _PATH, validate_only=True)
    [rec] = caplog.records
    assert "'1.b1'" in rec.getMessage() and "not restored" in rec.getMessage()


def test_validate_only_off_still_refuses_both(monkeypatch):
    monkeypatch.setattr(
        "spectramr.infrastructure.checkpointing.seed_guard.SEED_RULE_VERSION", "1.b2"
    )
    with pytest.raises(SeedRecordMissingError):
        check_seed_record({}, _PATH, validate_only=False)
    with pytest.raises(SeedRuleMismatchError):
        check_seed_record({"seeds": _record("1.b1")}, _PATH, validate_only=False)
