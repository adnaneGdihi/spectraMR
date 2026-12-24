"""Tests for scripts/diagnostics/ulf_pixel_bandwidth.py on synthetic sidecars."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.utils.repo_scripts import load_script_module

SCRIPT = load_script_module("scripts/diagnostics/ulf_pixel_bandwidth.py", "ulf_pixel_bandwidth")


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload))
    return path


def test_reads_the_tag_keyed_dump_form(tmp_path: Path) -> None:
    side = _write(tmp_path / "a.json", {"(0018, 0095)": "130.2", "(0008, 103E)": "T1w"})
    row = SCRIPT.read_sidecar(side)
    assert row == {"pixel_bandwidth_hz": 130.2, "series": "T1w", "related": {}}


def test_reads_the_named_and_wrapped_forms(tmp_path: Path) -> None:
    named = SCRIPT.read_sidecar(_write(tmp_path / "a.json", {"PixelBandwidth": 64.0}))
    wrapped = SCRIPT.read_sidecar(
        _write(tmp_path / "b.json", {"00180095": {"vr": "DS", "Value": [64.0]}})
    )
    assert named["pixel_bandwidth_hz"] == wrapped["pixel_bandwidth_hz"] == 64.0


def test_an_absent_tag_is_reported_absent_and_nothing_is_derived(tmp_path: Path) -> None:
    _write(tmp_path / "a.json", {"(0018, 0080)": 1500, "(0008, 103E)": "T2w"})
    _write(tmp_path / "b.json", {"(0008, 103E)": "T2w", "ReceiverBandwidth": 20000})
    _write(tmp_path / "c.json", {"(0018, 0095)": 100, "(0008, 103E)": "FLAIR"})
    groups = SCRIPT.summarise(tmp_path, "*.json")
    assert groups["T2w"] == {
        "files": 2,
        "absent": 2,
        "values": set(),
        "related": {"ReceiverBandwidth"},
    }
    assert groups["FLAIR"]["values"] == {100.0} and groups["FLAIR"]["absent"] == 0


def test_an_empty_tree_exits_loudly(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no sidecars"):
        SCRIPT.summarise(tmp_path, "*.json")
