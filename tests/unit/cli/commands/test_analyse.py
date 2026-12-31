"""``spectramr analyse`` as a command, and the shipped example configs."""

from pathlib import Path

import pytest

from spectramr.cli.app import main
from tests.utils.corpus import tracked_yamls

EXAMPLES = tracked_yamls(Path(__file__).parents[4] / "experiments" / "analysis")


def test_the_list_names_steps_ports_and_options(capsys) -> None:
    assert main(["analyse", "--list"]) == 0
    text = capsys.readouterr().out
    assert "  reads   mask: mask optional" in text and "  reads   effects: volume several" in text
    assert "  option  fwhm_mm: required" in text and "  option  shifts: 20" in text


def test_a_config_is_needed(caplog) -> None:
    assert main(["analyse"]) == 2
    assert "needs --config, or --list" in caplog.text
    assert main(["analyse", "--config", "/no/such.yaml", "--check"]) == 2


def test_there_are_examples() -> None:
    assert len(EXAMPLES) >= 6


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_the_examples_pass_the_audit(path, capsys) -> None:
    assert main(["audit", str(path)]) == 0
    assert "analysis resolves: " in capsys.readouterr().out


def test_together_the_examples_show_every_step() -> None:
    from spectramr.infrastructure.analysis import ANALYSIS_STEPS
    from spectramr.infrastructure.analysis.plan import load_plan

    shown = {step.entry.name for path in EXAMPLES for step in load_plan(path).steps}
    assert set(ANALYSIS_STEPS) - shown == set()


def test_the_page_names_every_step_and_kind() -> None:
    from spectramr.data.analysis import KINDS
    from spectramr.infrastructure.analysis import ANALYSIS_STEPS

    page = (Path(__file__).parents[4] / "docs" / "analyse.rst").read_text(encoding="utf-8")
    assert [n for n in (*ANALYSIS_STEPS, *KINDS) if f"``{n}``" not in page] == []
