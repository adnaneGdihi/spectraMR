"""``kspace_program.py``: retried Slurm calls, adoption of a job queued before a timeout, and the guard.

The printed script runs under bash against the stubs of ``kp_stub_harness``. The ``test_mutated_*`` cases
plant a mutation (retry on every error, no adoption, no duplicate cancel, a guard that tolerates an unreadable
queue) and assert the script then misbehaves, so the real test named in each comment would be red.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from kp_stub_harness import DISCOVER, P22, PREFLIGHT, run


def test_a_timeout_is_retried_with_backoff_and_then_succeeds(tmp_path: Path) -> None:
    r = run(tmp_path, DISCOVER, ["timeout", "ok"])
    assert r.code == 0 and len(r.log("sbatch")) == 2
    assert r.log("sleep") == ["15"] and "retrying in 15s" in r.err
    assert r.jobs == ["p2_discover\t1002"] and r.log("scancel") == []


def test_five_timeouts_wait_15_30_60_120_then_fail_within_225_seconds(tmp_path: Path) -> None:
    r = run(tmp_path, DISCOVER, ["timeout"] * 5)
    assert r.code != 0 and len(r.log("sbatch")) == 5
    assert r.log("sleep") == ["15", "30", "60", "120"] and r.slept == 225
    assert r.log("scancel") == [] and r.jobs == []


def test_an_error_that_is_not_transient_is_not_retried(tmp_path: Path) -> None:
    r = run(tmp_path, DISCOVER, ["invalid", "ok"])
    assert r.code != 0 and len(r.log("sbatch")) == 1 and r.log("sleep") == []
    assert "Invalid feature specification" in r.err and r.jobs == []


def test_the_job_id_is_the_id_alone_even_when_sbatch_appends_the_cluster(tmp_path: Path) -> None:
    r = run(tmp_path, P22, ["cluster", "ok"])
    assert r.code == 0 and r.jobs == ["p22_axis\t1001", "p22\t1002"]
    assert "--dependency=afterok:1001" in r.log("sbatch")[1]


def test_every_job_carries_this_runs_tag(tmp_path: Path) -> None:
    r = run(tmp_path, P22, [])
    tags = [t for call in r.log("sbatch") for t in call.split() if t.startswith("--comment=kp:")]
    assert len(tags) == 2 and tags[0].endswith(":p22_axis") and tags[1].endswith(":p22")
    assert tags[0].rsplit(":", 1)[0] == tags[1].rsplit(":", 1)[0]  # one run id for the whole script


def test_a_timeout_after_the_job_was_queued_adopts_it_instead_of_resubmitting(
    tmp_path: Path,
) -> None:
    r = run(tmp_path, DISCOVER, ["lost", "ok"])
    assert r.code == 0 and len(r.log("sbatch")) == 1
    assert r.jobs == ["p2_discover\t1001"] and "adopted 1001 queued before the timeout" in r.err
    assert r.log("scancel") == []


def test_a_timeout_before_the_job_was_queued_resubmits(tmp_path: Path) -> None:
    r = run(tmp_path, DISCOVER, ["timeout", "ok"])
    assert len(r.log("sbatch")) == 2 and "adopted" not in r.err and r.jobs == ["p2_discover\t1002"]
    assert len(r.log("squeue")) == 2  # one look before resubmitting, one for duplicates after


def test_a_submission_that_lands_late_is_cancelled_as_a_duplicate_and_the_returned_id_is_kept(
    tmp_path: Path,
) -> None:
    r = run(tmp_path, DISCOVER, ["late", "ok"])
    assert r.code == 0 and len(r.log("sbatch")) == 2 and r.jobs == ["p2_discover\t1002"]
    assert r.log("scancel") == ["1001"] and "cancelling duplicate 1001" in r.err


def test_a_queue_read_inside_a_retry_is_one_attempt_so_a_job_waits_at_most_225_seconds(
    tmp_path: Path,
) -> None:
    r = run(tmp_path, P22, ["ok", "lost", "ok"], KP_SQUEUE_K="timeout")
    queue_reads = r.log("squeue")
    assert len(queue_reads) == 1 + 5  # one adoption read, then the sweep's five attempts
    assert r.log("sleep")[0] == "15" and r.slept <= 15 + 225  # the sweep alone may wait 225 s


def test_the_guard_refuses_to_pull_when_the_queue_cannot_be_read(tmp_path: Path) -> None:
    r = run(tmp_path, PREFLIGHT, [], KP_ORIGIN="bbb", KP_SQUEUE="timeout")
    assert r.code == 1 and "cannot read the queue" in r.err
    assert r.log("sleep") == ["15", "30", "60", "120"] and len(r.log("squeue")) == 5
    assert not any("pull" in g for g in r.log("git")) and r.log("sbatch") == []


def test_the_guard_pulls_when_the_queue_recovers_empty_and_not_when_jobs_are_pending(
    tmp_path: Path,
) -> None:
    ok = run(tmp_path / "a", PREFLIGHT, [], KP_ORIGIN="bbb", KP_SQUEUE="flaky")
    assert ok.code == 0 and ok.log("sleep") == ["15"] and "git pull --ff-only" in ok.log("git")
    held = run(tmp_path / "b", PREFLIGHT, [], KP_ORIGIN="bbb", KP_SQUEUE="pending")
    assert (
        held.code == 1 and "from this checkout are pending" in held.err and held.log("sleep") == []
    )
    assert "git pull --ff-only" not in held.log("git")


@pytest.mark.parametrize("queue", ["pending", "pending_below"])
def test_the_guard_refuses_a_pull_under_a_pending_job_of_this_checkout(
    tmp_path: Path, queue: str
) -> None:
    r = run(tmp_path, PREFLIGHT, [], KP_ORIGIN="bbb", KP_SQUEUE=queue)
    assert r.code == 1 and "submitted from this checkout are pending (424" in r.err
    assert "git pull --ff-only" not in r.log("git") and r.log("sbatch") == []
    assert any("%i %Z" in c for c in r.log("squeue"))


def test_the_guard_pulls_past_pending_jobs_of_other_checkouts(tmp_path: Path) -> None:
    """Another path, a sibling clone sharing the prefix, and the parent directory are not this checkout."""
    r = run(tmp_path, PREFLIGHT, [], KP_ORIGIN="bbb", KP_SQUEUE="foreign")
    assert r.code == 0, r.err
    assert "git pull --ff-only" in r.log("git")


def test_mutated_guard_without_the_checkout_filter_refuses_a_foreign_job(tmp_path: Path) -> None:
    def unscoped(text: str) -> str:
        return text.replace('test -z "$ours"', 'test -z "$pending"')

    r = run(tmp_path, PREFLIGHT, [], mutate=unscoped, KP_ORIGIN="bbb", KP_SQUEUE="foreign")
    # test_the_guard_pulls_past_pending_jobs_of_other_checkouts would be red
    assert r.code == 1 and "git pull --ff-only" not in r.log("git")


def test_mutated_guard_pulls_on_an_unreadable_queue(tmp_path: Path) -> None:
    def tolerate(text: str) -> str:
        head, tail = text.split("pending=$(kp_slurm squeue", 1)
        line, rest = tail.split("\n", 1)
        return (
            head
            + "pending=$(kp_slurm squeue"
            + line.split(") ||", 1)[0]
            + ") || pending=''\n"
            + rest
        )

    r = run(tmp_path, PREFLIGHT, [], mutate=tolerate, KP_ORIGIN="bbb", KP_SQUEUE="timeout")
    assert "git pull --ff-only" in r.log("git")  # test_the_guard_refuses_... would be red


def test_mutated_retry_loop_retries_an_invalid_request(tmp_path: Path) -> None:
    r = run(
        tmp_path,
        DISCOVER,
        ["invalid", "ok"],
        mutate=lambda t: t.replace("! grep -qiE", "grep -qiE"),
    )
    assert len(r.log("sbatch")) == 2  # test_an_error_that_is_not_transient_... would be red


def test_mutated_retry_without_adoption_double_submits(tmp_path: Path) -> None:
    r = run(
        tmp_path,
        DISCOVER,
        ["lost", "ok"],
        mutate=lambda t: t.replace('if [ -n "$id" ]; then', "if false; then"),
    )
    assert (
        len(r.log("sbatch")) == 2
    )  # test_a_timeout_after_the_job_was_queued_adopts_... would be red


def test_mutated_retry_without_the_duplicate_check_leaves_two_jobs(tmp_path: Path) -> None:
    r = run(
        tmp_path,
        DISCOVER,
        ["late", "ok"],
        mutate=lambda t: t.replace('kp_dedupe "$tag" "${out%%;*}"', "true"),
    )
    assert r.log("scancel") == []  # test_a_submission_that_lands_late_... would be red
