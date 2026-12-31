"""Settings read as text, and an arm's cell shows only what it changes."""

from __future__ import annotations

import json

import pytest

from spectramr.infrastructure.reporting.hub.setting_text import (
    change_text,
    setting_label,
    setting_text,
)

MASK = {"name": "random_mask", "kwargs": {"acceleration": 4, "pattern": "poisson"}}
MAPS = {"name": "espirit_sensitivity", "kwargs": {"acs_size": 24}}


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (None, "not set"),
        (True, "on"),
        (0.5, "0.5"),
        ("[]", "none"),
        (json.dumps([MASK, MAPS]), "random mask, espirit sensitivity"),
        ('[{"weight":0.1}]', "weight 0.1"),
        ("[not json", "[not json"),
    ],
)
def test_setting_text(value: object, text: str) -> None:
    assert setting_text(value) == text


def test_change_names_added_removed_and_moved_components() -> None:
    r8 = {"name": "random_mask", "kwargs": {"acceleration": 8, "pattern": "poisson"}}
    assert change_text(json.dumps([MAPS]), "[]") == "+ espirit sensitivity (acs size 24)"
    assert change_text("[]", json.dumps([MASK])) == "\u2212 random mask"
    assert change_text(json.dumps([r8]), json.dumps([MASK])) == "random mask: acceleration 4 → 8"


def test_repeated_component_falls_back_to_the_whole_list() -> None:
    assert change_text(json.dumps([MASK, MASK]), json.dumps([MASK])) == "random mask, random mask"


def test_label_keeps_the_last_key() -> None:
    assert setting_label("data.r2r_split_angle_deg") == "r2r split angle deg"
