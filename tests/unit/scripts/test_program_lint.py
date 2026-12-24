"""``scripts/kspace_filling/program_lint.py``: one planted line per rule, and the shapes each rule can take.

The driver refuses to submit a script this checker rejects, so a blind spot here is a blind spot
on the cluster. Each case plants a line that must be rejected; the negative cases pin that the
checker reads sbatch's own options and not the job body (``mkdir -p`` inside ``--wrap`` is fine).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "kspace_filling" / "program_lint.py"
SPEC = importlib.util.spec_from_file_location("program_lint", SCRIPT)
lint = importlib.util.module_from_spec(SPEC)
sys.modules["program_lint"] = lint
SPEC.loader.exec_module(lint)

OK = "J_a=$(kp_slurm sbatch --parsable --job-name=kp_a --time=00:05:00 --wrap 'cd /r && true')"


def _problems(*lines: str) -> list[str]:
    return lint.lint_script("\n".join(lines))


def test_a_clean_chain_passes() -> None:
    dep = "J_b=$(kp_slurm sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$J_a --wrap 'true')"
    assert _problems(OK, dep) == []


@pytest.mark.parametrize(
    "options",
    ["-p gpu", "-pgpu", "--partition gpu", "--partition=gpu", "--time=1:00:00 -p compute"],
)
def test_a_partition_on_sbatch_is_rejected(options: str) -> None:
    [problem] = _problems(f"J_a=$(kp_slurm sbatch --parsable {options} --wrap 'true')")
    assert "partition" in problem


#: sbatch long options sharing a prefix with --partition: --parsable (up to --par). getopt_long takes any
#: unambiguous prefix, so --part.. --partition all mean --partition, assuming no other sbatch option starts --part.
@pytest.mark.parametrize(
    "options",
    ["--part=gpu", "--parti gpu", "--partit=gpu", "--partitio gpu", "--part gpu"],
)
def test_an_abbreviated_partition_is_rejected(options: str) -> None:
    [problem] = _problems(f"J_a=$(kp_slurm sbatch --parsable {options} --wrap 'true')")
    assert "partition" in problem


@pytest.mark.parametrize("options", ["--parsable", "--pars", "--profile=task", "--priority=1"])
def test_options_that_are_not_a_partition_prefix_stay_allowed(options: str) -> None:
    assert _problems(f"J_a=$(kp_slurm sbatch {options} --wrap 'true')") == []


def test_slurm_partition_key_is_rejected_on_campaign_commands() -> None:
    for line in (
        "spectramr campaign submit c.yaml --slurm partition=gpu",
        "spectramr campaign infer d --only a --slurm=partition=gpu",
        "spectramr campaign submit c.yaml -p gpu",
    ):
        assert any("partition" in p for p in _problems(line)), line
    assert _problems("spectramr campaign submit c.yaml --slurm time=01:00:00 --slurm gpus=1") == []


def test_mkdir_p_inside_a_job_body_is_not_a_partition() -> None:
    assert (
        _problems(
            "J_a=$(kp_slurm sbatch --parsable --wrap 'mkdir -p /out && ls -p /out')",
            "mkdir -p /out",
        )
        == []
    )


def test_sbatch_without_wrap_is_rejected() -> None:
    assert any("--wrap" in p for p in _problems("J_a=$(kp_slurm sbatch --parsable job.sh)"))


@pytest.mark.parametrize(
    "git",
    [
        "git pull",
        "git checkout dev",
        "git switch dev",
        "git fetch origin",
        "git -C /r pull --ff-only",
    ],
)
def test_a_job_that_moves_the_checkout_is_rejected(git: str) -> None:
    [problem] = _problems(f"J_a=$(kp_slurm sbatch --parsable --wrap 'cd /r && {git} && run')")
    assert "git" in problem


def test_git_status_and_log_in_a_job_are_allowed() -> None:
    assert (
        _problems("J_a=$(kp_slurm sbatch --parsable --wrap 'git rev-parse HEAD && git log -1')")
        == []
    )


def test_the_submitter_guard_may_pull() -> None:
    assert _problems("git fetch -q origin dev", "git pull --ff-only") == []


@pytest.mark.parametrize(
    "dep", ["afterok:$J_missing", "afterany:$J_a", "afterok:123", "after:$J_a"]
)
def test_a_dependency_must_be_afterok_on_an_earlier_job(dep: str) -> None:
    [problem] = _problems(OK, f"J_b=$(kp_slurm sbatch --parsable --dependency={dep} --wrap 'true')")
    assert "dependency" in problem


def test_a_dependency_on_a_later_job_is_rejected() -> None:
    first = "J_b=$(kp_slurm sbatch --parsable --dependency=afterok:$J_a --wrap 'true')"
    assert _problems(first, OK)


@pytest.mark.parametrize(
    "line",
    ["spectramr campaign infer d --only a --force", "J_a=$(kp_slurm sbatch --wrap 'x --force')"],
)
def test_force_is_rejected_anywhere(line: str) -> None:
    assert any("--force" in p for p in _problems(line))


def test_comments_and_blank_lines_are_not_read() -> None:
    assert _problems("# sbatch -p gpu is a note, not a command", "") == []


def test_problems_carry_their_line_number() -> None:
    [problem] = _problems("true", "J_a=$(kp_slurm sbatch --partition=x --wrap 'true')")
    assert problem.startswith("line 2:")


@pytest.mark.parametrize(
    ("line", "tool"),
    [
        ("J_a=$(sbatch --parsable --wrap 'true')", "sbatch"),
        ('pending=$(squeue -u "$USER" -h -t PD)', "squeue"),
        ("scancel $J_a", "scancel"),
        ("true && scancel $J_a", "scancel"),
    ],
)
def test_a_slurm_client_outside_the_retry_wrapper_is_rejected(line: str, tool: str) -> None:
    assert any(f"{tool} is called outside kp_slurm" in p for p in _problems(line))


def test_the_wrapped_clients_are_accepted() -> None:
    assert (
        _problems(
            OK, 'pending=$(kp_slurm squeue -u "$USER" -h -t PD)', 'kp_slurm scancel "${J[@]}"'
        )
        == []
    )


@pytest.mark.parametrize(
    "options",
    ["-p gpu", "-pgpu", "--partition gpu", "--partition=gpu", "--time=1:00:00 -p compute"],
)
def test_a_partition_inside_the_wrapped_call_is_still_rejected(options: str) -> None:
    [problem] = _problems(f"J_a=$(kp_slurm sbatch --parsable {options} --wrap 'true')")
    assert "partition" in problem


def test_a_bad_dependency_and_a_missing_wrap_inside_the_wrapped_call_are_still_rejected() -> None:
    [dep] = _problems(
        OK, "J_b=$(kp_slurm sbatch --parsable --dependency=afterany:$J_a --wrap 'true')"
    )
    assert "dependency" in dep
    assert any("--wrap" in p for p in _problems("J_a=$(kp_slurm sbatch --parsable job.sh)"))
