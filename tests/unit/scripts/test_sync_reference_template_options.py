"""The reference-template sync script repairs each drift shape and is a no-op when in step."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from spectramr.config.schemas.reference_template import TEMPLATE, parse_template

_SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts/maintenance/sync_reference_template_options.py"
)


@pytest.fixture(scope="module")
def sync():
    spec = importlib.util.spec_from_file_location("_sync_reference_template", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sync


@pytest.fixture(scope="module")
def committed() -> list[str]:
    return TEMPLATE.read_text().splitlines()


def test_the_committed_template_is_in_step(sync, committed):
    """Drift means: run scripts/maintenance/sync_reference_template_options.py."""
    assert sync(committed) == (committed, [])


def _line_of(lines: list[str], path: str) -> int:
    return parse_template(lines)[path]["line"] - 1


def test_a_drifted_option_list_is_rewritten(sync, committed):
    planted = list(committed)
    at = _line_of(planted, "data.split.type")
    assert "'random', " in planted[at]
    planted[at] = planted[at].replace("'random', ", "")
    assert sync(planted)[0] == committed


def test_an_invented_option_is_removed(sync, committed):
    planted = list(committed)
    at = _line_of(planted, "data.split.type")
    planted[at] = planted[at].rstrip() + ", 'by_moon_phase'"
    assert sync(planted)[0] == committed


def test_a_missing_constrained_field_is_documented_again(sync, committed):
    planted = list(committed)
    del planted[_line_of(planted, "certification.pac_bayes.risk_loss")]
    assert "certification.pac_bayes.risk_loss" not in parse_template(planted)
    repaired = parse_template(sync(planted)[0])
    assert repaired["certification.pac_bayes.risk_loss"]["options"] == "'nmse'"


def test_a_commented_key_the_schema_lacks_is_deleted(sync, committed):
    planted = list(committed)
    at = _line_of(planted, "certification.pac_bayes.risk_loss")
    planted[at:at] = [
        "#     no_such_block:",
        "#       knob: 'a'                    # options: 'a', 'b'",
    ]
    assert sync(planted)[0] == committed


def test_a_live_key_the_schema_lacks_is_reported_and_kept(sync, committed):
    planted = [*committed, "no_such_top_level_block:", "  knob: 1"]
    lines, live = sync(planted)
    assert lines == planted
    assert live == ["no_such_top_level_block", "no_such_top_level_block.knob"]
