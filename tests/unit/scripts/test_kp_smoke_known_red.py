"""``smoke_known_red.py``: planted junit reports, one per way the gate must go red or stay green."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "kspace_filling" / "smoke_known_red.py"
SPEC = importlib.util.spec_from_file_location("smoke_known_red", SCRIPT)
skr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(skr)

VF = ("tests.smoke.test_vf_smoke", "test_vf_experiment_smoke[experiments/inprogress/vf/a.yaml]")
KS = (
    "tests.smoke.test_experiments_smoke",
    "test_experiment_smoke[experiments/inprogress/kspace_filling/c0.yaml]",
)
CLS = ("tests.smoke.test_deep_config_integrity.TestDeep", "test_keys[abl_with_unwarp.yaml]")
OK = ("tests.smoke.test_fit_paradigms_smoke", "test_diffusion_family_smoke[cold]")


def junit(tmp_path: Path, failed=(), errored=(), passed=(OK,)) -> Path:
    cases = [
        f'<testcase classname="{c}" name="{n}"><failure message="x"/></testcase>' for c, n in failed
    ]
    cases += [
        f'<testcase classname="{c}" name="{n}"><error message="x"/></testcase>' for c, n in errored
    ]
    cases += [f'<testcase classname="{c}" name="{n}"/>' for c, n in passed]
    path = tmp_path / "smoke.xml"
    path.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>")
    return path


@pytest.fixture
def known(tmp_path: Path) -> Path:
    path = tmp_path / "known.txt"
    path.write_text(
        "# comment\ntests/smoke/test_vf_smoke.py::test_vf_experiment_smoke[[]*]\n"
        "tests/smoke/test_deep_config_integrity.py::*[[]abl_with_unwarp.yaml]\n"
    )
    return path


def run(xml: Path, known: Path, rc: int = 1) -> int:
    return skr.main(["--junit", str(xml), "--pytest-rc", str(rc), "--known", str(known)])


def test_node_id_keeps_the_class_segment() -> None:
    assert (
        skr.node_id(*CLS)
        == "tests/smoke/test_deep_config_integrity.py::TestDeep::test_keys[abl_with_unwarp.yaml]"
    )


def test_only_known_failures_pass(tmp_path, known, capsys) -> None:
    assert run(junit(tmp_path, failed=[VF, CLS]), known) == 0
    assert "2 known-red, 0 new" in capsys.readouterr().out


@pytest.mark.parametrize("where", ["failed", "errored"])
def test_a_new_failure_fails_the_gate(tmp_path, known, capsys, where) -> None:
    assert run(junit(tmp_path, **{where: [VF, KS]}), known) == 1
    assert "NEW FAILURE: tests/smoke/test_experiments_smoke.py::" in capsys.readouterr().out


def test_a_known_entry_that_passes_is_reported_stale(tmp_path, known, capsys) -> None:
    assert run(junit(tmp_path, failed=[VF]), known) == 0
    assert (
        "STALE known-red (no longer fails; remove it): tests/smoke/test_deep_config_integrity"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize("rc", [2, 3, 4, 5])
def test_an_incomplete_pytest_run_is_not_a_result(tmp_path, known, rc) -> None:
    assert run(junit(tmp_path), known, rc=rc) == 2


def test_a_missing_report_is_not_a_result(tmp_path, known) -> None:
    assert run(tmp_path / "absent.xml", known, rc=0) == 2


def test_the_committed_list_holds_no_kspace_filling_entry() -> None:
    patterns = skr.known_patterns(SCRIPT.parent / "preflight_smoke_known_red.txt")
    assert patterns and not any(
        "kspace_filling" in p or "stochastic_interpolants" in p for p in patterns
    )


def test_a_pattern_for_one_parametrised_id_never_covers_a_sibling_id(tmp_path, capsys) -> None:
    known = tmp_path / "one.txt"
    known.write_text("tests/smoke/test_experiments_smoke.py::test_experiment_smoke[[]a.yaml]\n")
    a = ("tests.smoke.test_experiments_smoke", "test_experiment_smoke[a.yaml]")
    b = ("tests.smoke.test_experiments_smoke", "test_experiment_smoke[b.yaml]")
    assert run(junit(tmp_path, failed=[a, b]), known) == 1
    out = capsys.readouterr().out
    assert "2 failed, 1 known-red, 1 new" in out
    assert (
        "NEW FAILURE: tests/smoke/test_experiments_smoke.py::test_experiment_smoke[b.yaml]" in out
    )
    assert (
        "NEW FAILURE: tests/smoke/test_experiments_smoke.py::test_experiment_smoke[a.yaml]"
        not in out
    )


def test_node_id_of_a_test_module_inside_a_test_named_directory() -> None:
    assert (
        skr.node_id("tests.smoke.test_pkg.test_mod.TestC", "test_y[p]")
        == "tests/smoke/test_pkg/test_mod.py::TestC::test_y[p]"
    )
