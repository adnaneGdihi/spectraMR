"""Tests for ``scripts/kspace_filling/verify_model.py``: verdict table, exit code and login-node safety."""

from __future__ import annotations

import subprocess
import sys

import pytest

from tests.unit.scripts.kp_verify_helpers import KS, load

vm = load("verify_model")
FAIL, MISSING, PASS, PENDING, RUNNING, Item = (
    vm.FAIL,
    vm.MISSING,
    vm.PASS,
    vm.PENDING,
    vm.RUNNING,
    vm.Item,
)
exit_code, markdown, mean_of, render = vm.exit_code, vm.markdown, vm.mean_of, vm.render


def items(*verdicts: str) -> list[Item]:
    return [Item(f"i{n}", v, "d", "cmd") for n, v in enumerate(verdicts)]


@pytest.mark.parametrize(
    ("verdicts", "code"),
    [
        ((PASS, PASS), 0),
        ((PASS, FAIL), 1),
        ((PENDING, PASS), 2),
        ((RUNNING,), 2),
        ((MISSING, PASS), 2),
        ((FAIL, MISSING, PENDING), 1),
    ],
)
def test_exit_code_is_one_on_any_fail_two_on_incomplete_else_zero(verdicts, code) -> None:
    assert exit_code(items(*verdicts)) == code


def test_render_has_a_verdict_line_per_item_and_a_next_line_only_when_not_passing() -> None:
    text = render("t", items(PASS, FAIL))
    assert text.count("\nVERDICT ") == 2
    assert "VERDICT PASS" in text and "VERDICT FAIL" in text
    assert "NEXT i1: cmd" in text and "NEXT i0" not in text
    assert text.endswith("OVERALL FAIL (exit 1)")


def test_markdown_escapes_pipes_so_a_detail_cannot_break_the_table() -> None:
    row = markdown("t", [Item("a", FAIL, "x|y", "c")]).splitlines()[-2]
    assert row.count("|") - row.count("\\|") == 5


def test_mean_of_skips_non_finite_cases() -> None:
    assert mean_of({"a": 1.0, "b": float("nan"), "c": 3.0}) == 2.0
    assert mean_of(float("inf")) != mean_of(float("inf"))


def test_the_verify_modules_import_no_heavy_package() -> None:
    """Planted check for login-node safety: importing every module must not pull torch, pandas, scipy or spectramr."""
    code = (
        f"import sys; sys.path.insert(0, {str(KS)!r}); import program_verify, kspace_program\n"
        "bad = [m for m in ('torch','pandas','scipy','numpy','spectramr') if m in sys.modules]\n"
        "sys.exit(1 if bad else 0)"
    )
    p = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert p.returncode == 0, p.stderr
