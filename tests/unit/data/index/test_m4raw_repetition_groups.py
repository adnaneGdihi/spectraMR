"""Tests for the relocated M4Raw repetition-group discovery (data SSOT).

The grouping helper moved out of ``scripts/sim2rank/sim2rank.py`` into the data
layer so ``src/`` no longer imports from ``scripts/`` (CLAUDE.md pitfall #13,
merge-blocking). These pin the canonical location, the grouping behaviour, and the
backward-compatible re-export alias the legacy engine still uses.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import pytest

from spectramr.data.index.m4raw_identity import repetition_group_key
from spectramr.data.index.m4raw_repetition_groups import discover_repetition_groups


def _touch(p: Path) -> Path:
    p.write_bytes(b"fake-h5")
    return p


def test_groups_by_stripped_stem(tmp_path: Path) -> None:
    # Two subjects x two reps each -> two multi-rep groups.
    for name in ["sub1_T101", "sub1_T102", "sub2_T101", "sub2_T102"]:
        _touch(tmp_path / f"{name}.h5")
    groups = discover_repetition_groups(tmp_path)
    assert len(groups) == 2
    assert all(len(g) == 2 for g in groups)


def test_caps_group_count(tmp_path: Path) -> None:
    for s in range(4):
        for rep in ("01", "02"):
            _touch(tmp_path / f"sub{s}_T1{rep}.h5")
    groups = discover_repetition_groups(tmp_path, max_subjects=1, max_contrasts=2)
    assert len(groups) == 2  # capped at max_subjects * max_contrasts


def test_missing_h5_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_repetition_groups(tmp_path)


def test_legacy_alias_reexports_canonical() -> None:
    # The legacy engine keeps the private name as a re-export so its callers (and
    # tests patching ``scripts.sim2rank.sim2rank._discover_repetition_groups``) work
    # without ``src`` importing from ``scripts``.
    pytest.importorskip("scripts.sim2rank.sim2rank")  # not in the public export
    from scripts.sim2rank.sim2rank import _discover_repetition_groups

    assert _discover_repetition_groups is discover_repetition_groups


def test_no_multirep_raises(tmp_path: Path) -> None:
    # Singletons are a silent noisy-reference hazard; the caller must opt in.
    _touch(tmp_path / "lonely_T101.h5")
    _touch(tmp_path / "other_T201.h5")
    with pytest.raises(ValueError, match="multi-repetition"):
        discover_repetition_groups(tmp_path)


def test_allow_singletons_keeps_them(tmp_path: Path) -> None:
    _touch(tmp_path / "lonely_T101.h5")
    _touch(tmp_path / "other_T201.h5")
    groups = discover_repetition_groups(tmp_path, allow_singletons=True)
    assert sorted(len(g) for g in groups) == [1, 1]


def test_truncation_is_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    for s in range(4):
        for rep in ("01", "02"):
            _touch(tmp_path / f"sub{s}_T1{rep}.h5")
    with caplog.at_level(logging.INFO, logger="spectramr.data.index.m4raw_repetition_groups"):
        groups = discover_repetition_groups(tmp_path, max_subjects=1, max_contrasts=2)
    assert len(groups) == 2
    assert "kept 2 of 4" in caplog.text.lower()
    assert "max_subjects=1" in caplog.text and "max_contrasts=2" in caplog.text


def test_no_cap_keeps_all(tmp_path: Path) -> None:
    for s in range(4):
        for rep in ("01", "02"):
            _touch(tmp_path / f"sub{s}_T1{rep}.h5")
    assert len(discover_repetition_groups(tmp_path)) == 4


def test_group_key_matches_identity_owner(tmp_path: Path) -> None:
    names = [
        "2022061003_T101",
        "2022061003_T102",
        "2022061003_FLAIR01",
        "2022061003_FLAIR02",
        "ab",  # short stem: its own group under the identity rule
        "ac",
        "abc01",  # 3 chars: key "abc"
        "abc02",
    ]
    for n in names:
        _touch(tmp_path / f"{n}.h5")
    groups = discover_repetition_groups(tmp_path, allow_singletons=True)
    counts = Counter(repetition_group_key(n) for n in names)
    returned = {}
    for g in groups:
        keys = {repetition_group_key(p.name.split(".")[0]) for p in g}
        assert len(keys) == 1, "a group mixes identity keys"
        returned[keys.pop()] = len(g)
    assert returned == {k: c for k, c in counts.items() if c >= 2}


def test_short_stems_are_not_merged(tmp_path: Path) -> None:
    # The source's old rule ``stem[:-2]`` collapsed every 2-char stem into "".
    _touch(tmp_path / "ab.h5")
    _touch(tmp_path / "ac.h5")
    groups = discover_repetition_groups(tmp_path, allow_singletons=True)
    assert sorted(len(g) for g in groups) == [1, 1]


@pytest.mark.parametrize(
    "stem",
    ["2022061003_T101", "2022061003_T102", "2022061003_FLAIR01", "2022061003_FLAIR02"],
)
def test_three_rules_agree_on_real_stems(stem: str) -> None:
    from spectramr.data.index.m4raw_identity import repetition_group_key as owner
    from spectramr.data.sources.m4raw_source import M4RawSource

    assert M4RawSource._group_id([Path(f"{stem}.h5")]) == owner(stem)


def test_source_group_id_on_short_stem_matches_owner() -> None:
    from spectramr.data.index.m4raw_identity import repetition_group_key as owner
    from spectramr.data.sources.m4raw_source import M4RawSource

    assert M4RawSource._group_id([Path("ab.h5")]) == owner("ab")
