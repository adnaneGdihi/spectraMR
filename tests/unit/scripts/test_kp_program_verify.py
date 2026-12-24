"""Tests for ``program_verify.py`` and its wiring into ``kspace_program.py``: the commands, exit codes and the report file."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.unit.scripts.kp_verify_helpers import (
    install_stubs,
    load,
    sacct_line,
    write_jobs,
    write_json,
)

kp, vm, vs = load("kspace_program"), load("verify_model"), load("verify_slurm")


@pytest.fixture(autouse=True)
def _stubs(tmp_path: Path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)


def run(tmp_path: Path, *argv: str) -> int:
    return kp.main(["--out", str(tmp_path / "out"), "--results-root", str(tmp_path / "res"), *argv])


def test_status_exits_two_without_jobs_and_writes_no_script(tmp_path: Path, capsys) -> None:
    assert run(tmp_path, "status") == 2
    out = capsys.readouterr().out
    assert "VERDICT MISSING" in out and "NEXT jobs.tsv: $K preflight" in out
    assert not list((tmp_path / "out").glob("*.sh")), (
        "a read-only command must not write or run a step script"
    )


def test_status_exits_one_on_a_failed_job_and_zero_when_all_completed(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    write_jobs(tmp_path / "out", [("preflight_smoke", "1")])
    install_stubs(tmp_path, monkeypatch, sacct_line("1", "k", "FAILED", "1:0"))
    assert run(tmp_path, "status") == 1
    install_stubs(tmp_path, monkeypatch, sacct_line("1", "k", "COMPLETED"))
    assert run(tmp_path, "status") == 0
    assert "OVERALL PASS (exit 0)" in capsys.readouterr().out


def test_verify_subcommands_parse_with_their_own_flags(tmp_path: Path, capsys) -> None:
    assert run(tmp_path, "verify", "phase2", "p23", "--arm", "x") == 2
    assert "p23" in capsys.readouterr().out
    assert (
        run(
            tmp_path,
            "verify",
            "phase2",
            "p25",
            "--arm",
            "x",
            "--p25-metric",
            "nmse",
            "--lower-is-better",
        )
        == 2
    )
    assert run(tmp_path, "verify", "phase0") == 2
    assert run(tmp_path, "verify", "fastmri-lines") == 2
    with pytest.raises(SystemExit):
        run(tmp_path, "verify", "campaign")


def test_phase2_without_an_arm_names_the_arm_dependent_checks_as_missing(
    tmp_path: Path, capsys
) -> None:
    run(tmp_path, "verify", "phase2")
    out = capsys.readouterr().out
    for name in ("p21/T1", "p22", "p23", "p24", "p25"):
        assert f"VERDICT MISSING {name}" in out.replace("  ", " ") or name in out


def test_the_commands_need_an_output_directory(monkeypatch) -> None:
    monkeypatch.delenv("KSPACE_PROGRAM_OUT", raising=False)
    with pytest.raises(SystemExit):
        kp.main(["status"])


def test_slurm_is_reached_only_through_kp_slurm_and_never_with_a_partition(
    monkeypatch, tmp_path: Path
) -> None:
    seen: list[list[str]] = []
    real = subprocess.run

    def spy(argv, *a, **k):
        seen.append(list(argv))
        return real(argv, *a, **k)

    monkeypatch.setattr(vs.subprocess, "run", spy)
    write_jobs(tmp_path / "out", [("preflight_smoke", "1")])
    install_stubs(tmp_path, monkeypatch, sacct_line("1", "k", "COMPLETED"))
    run(tmp_path, "status")
    (call,) = seen
    assert call[:2] == ["bash", "-c"] and 'kp_slurm "$@"' in call[2] and call[4] == "sacct"
    assert "-p" not in call and not any(t.startswith("--partition") for t in call)
    assert call[4:6] == ["sacct", "-X"] and not {"sbatch", "scancel"} & set(call[4:])


def test_report_writes_one_table_per_step_and_exits_with_the_worst_code(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    write_jobs(tmp_path / "out", [("preflight_audit", "2")])
    install_stubs(tmp_path, monkeypatch, sacct_line("2", "k", "FAILED", "1:0"))
    code = run(tmp_path, "report")
    md = (tmp_path / "out" / "program_status.md").read_text()
    for title in (
        "status",
        "verify preflight",
        "verify phase0",
        "verify phase2",
        "verify phase5-memory",
        "verify fastmri-lines",
    ):
        assert f"## {title}\n" in md
    assert "| Verdict | Item | Detail | Next |" in md and "Overall: exit 1" in md
    assert (
        code == 1 and f"wrote {tmp_path / 'out' / 'program_status.md'}" in capsys.readouterr().out
    )


def test_report_includes_campaigns_and_stage_a_when_given_and_survives_a_check_that_cannot_run(
    tmp_path: Path, capsys
) -> None:
    write_json(tmp_path / "camp" / "arm_a" / "resolved_config.json", {})
    code = run(
        tmp_path,
        "report",
        "--campaign",
        str(tmp_path / "camp"),
        "--campaign",
        str(tmp_path / "does_not_exist"),
        "--campaign-dir",
        str(tmp_path / "camp"),
        "--arm",
        "arm_a",
    )
    md = (tmp_path / "out" / "program_status.md").read_text()
    assert md.count("## verify campaign") == 2 and "## verify stage-a" in md
    assert "the check itself failed" in md and code == 1
    capsys.readouterr()


def test_the_driver_still_prints_scripts_for_the_submitting_steps(tmp_path: Path, capsys) -> None:
    assert run(tmp_path, "--dry-run", "phase5-memory") == 0
    assert capsys.readouterr().out.startswith("# kspace_program phase5-memory")
