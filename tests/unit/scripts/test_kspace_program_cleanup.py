"""``kspace_program.py``: cancelling a partial chain, and the sweep for a job lost to a timeout.

Run under bash with the stubs of ``kp_stub_harness``. The ``test_mutated_*`` cases plant a mutation (cleanup
removed, sweep removed, sweep matching any run) and assert the script then leaks or over-cancels, so the real
test named in each comment would be red.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from kp_stub_harness import P22, PREFLIGHT, prepare, run

SWEEP_PLAN = ["ok", "timeout", "timeout", "timeout", "timeout", "lost"]
ALL = ["phase2", "all", "--arm", "arm_x", "--m4raw-val-root", "/data/val"]


def test_a_failed_second_job_cancels_exactly_the_first(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "jobs.tsv").write_text("campaign_array\t999\n")
    r = run(tmp_path, P22, ["ok", "invalid"])
    assert r.code != 0 and r.log("scancel") == ["1001"]
    assert r.jobs == ["campaign_array\t999", "p22_axis\t1001", "p22_axis\t1001\tcancelled"]
    assert "cancelling the 1 job(s)" in r.err and "1001" in r.err


def test_a_failed_third_job_cancels_the_two_before_it_and_nothing_else(tmp_path: Path) -> None:
    r = run(tmp_path, PREFLIGHT, ["ok", "ok", "invalid"])
    assert r.code != 0 and r.log("scancel") == ["1001 1002"]
    assert [j.split("\t")[2] for j in r.jobs if j.count("\t") == 2] == ["cancelled", "cancelled"]
    assert not any("-t PD" in c for c in r.log("squeue"))  # the guard did not need the queue


def test_a_chain_that_dies_in_a_retry_wait_cancels_the_earlier_jobs(tmp_path: Path) -> None:
    r = run(tmp_path, P22, ["ok"] + ["timeout"] * 5)
    assert r.code != 0 and r.log("scancel") == ["1001"]


def test_a_failed_cancel_is_recorded_as_such_and_the_ids_are_printed(tmp_path: Path) -> None:
    r = run(tmp_path, P22, ["ok", "invalid"], KP_SCANCEL="fail")
    assert "p22_axis\t1001\tcancel_failed" in r.jobs and "cancel these by hand: 1001" in r.err


def test_an_id_that_already_finished_is_recorded_as_done_not_as_a_failure(tmp_path: Path) -> None:
    r = run(tmp_path, P22, ["ok", "invalid"], KP_SCANCEL="finished")
    assert "p22_axis\t1001\tdone" in r.jobs and "cancel these by hand" not in r.err


def test_the_known_jobs_are_cancelled_before_the_queue_is_swept(tmp_path: Path) -> None:
    r = run(tmp_path, P22, ["ok", "invalid"])
    order = [
        r.err.index(m)
        for m in ("cancelling the 1 job(s)", "sweeping the queue", "look for comment kp:")
    ]
    assert order == sorted(order) and r.log("scancel") == ["1001"]


@pytest.mark.parametrize(
    ("sig", "code"), [(signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)]
)
def test_a_signal_in_the_middle_of_a_chain_cancels_the_submitted_jobs(
    tmp_path: Path, sig, code
) -> None:
    script, env, stub, _ = prepare(tmp_path, PREFLIGHT, ["ok", "hang"])
    proc = subprocess.Popen(
        ["bash", str(script)], env=env, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    for _ in range(300):
        if (stub / "hanging").exists():
            break
        time.sleep(0.1)
    assert (stub / "hanging").exists(), "the second submission never started"
    os.killpg(proc.pid, sig)
    _, err = proc.communicate(timeout=30)
    assert proc.returncode == code
    assert (stub / "scancel.log").read_text().split() == ["1001"] and "cancelling" in err


def test_a_successful_chain_cancels_nothing(tmp_path: Path) -> None:
    r = run(tmp_path, PREFLIGHT, [])
    assert r.code == 0 and r.log("scancel") == [] and "cancelling" not in r.err
    assert r.jobs == ["preflight_smoke\t1001", "preflight_audit\t1002", "preflight_gate\t1003"]


def test_a_failure_after_the_last_submission_cancels_the_chain_too(tmp_path: Path) -> None:
    r = run(tmp_path, ALL, [])
    assert (
        r.code != 0 and len(r.log("sbatch")) == 3
    )  # p21, p22_axis, p22; then the stub python3 fails
    assert r.log("scancel") == ["1001 1002 1003"]


def test_an_unreadable_queue_during_a_retry_stops_and_cancels_the_chain(tmp_path: Path) -> None:
    r = run(tmp_path, P22, ["ok", "lost", "ok"], KP_SQUEUE_K="timeout")
    assert r.code != 0 and len(r.log("sbatch")) == 2  # no blind resubmission
    assert "cannot read the queue to see whether" in r.err and r.log("scancel") == ["1001"]
    assert "look for comment kp:" in r.err  # the sweep could not read the queue either


def test_the_sweep_cancels_a_job_lost_to_the_timeout_and_nothing_else(tmp_path: Path) -> None:
    # the last attempt queues the job, then the reply is lost: nothing adopts it, the sweep must
    r = run(tmp_path, P22, SWEEP_PLAN, KP_FOREIGN_EXT="1")
    assert r.code != 0 and len(r.log("sbatch")) == 6
    # known first, then the sweep; never 555/888 (another run's tag), 999 (this run's id plus a digit), 777 (a campaign)
    assert r.log("scancel") == ["1001", "1006"]
    assert "p22\t1006\tcancelled" in r.jobs


def test_a_failure_before_the_first_submission_touches_neither_queue_nor_jobs(
    tmp_path: Path,
) -> None:
    r = run(tmp_path, P22, [], KP_BRANCH="feature")
    assert r.code == 1 and "not on dev" in r.err
    assert r.log("squeue") == [] and r.log("scancel") == [] and r.log("sbatch") == []


def test_mutated_cleanup_leaves_the_partial_chain_running(tmp_path: Path) -> None:
    r = run(
        tmp_path,
        P22,
        ["ok", "invalid"],
        mutate=lambda t: t.replace('kp_slurm scancel "${ids[@]}"', "true"),
    )
    assert r.code != 0 and r.log("scancel") == []  # test_a_failed_second_job_... would be red


def test_mutated_cleanup_without_the_sweep_leaks_the_lost_job(tmp_path: Path) -> None:
    mutate = lambda t: t.replace('if [ -n "${KP_SENT:-}" ]; then', "if false; then")  # noqa: E731
    r = run(tmp_path, P22, SWEEP_PLAN, mutate=mutate)
    assert r.log("scancel") == ["1001"]  # test_the_sweep_cancels_a_job_lost_... would be red


def test_mutated_sweep_matching_a_longer_run_id_cancels_a_foreign_job(tmp_path: Path) -> None:
    mutate = lambda t: t.replace('"kp:$KP_RUN:"*)', '"kp:$KP_RUN"*)')  # noqa: E731
    r = run(tmp_path, P22, SWEEP_PLAN, mutate=mutate, KP_FOREIGN_EXT="1")
    assert any("999" in c for c in r.log("scancel"))  # test_the_sweep_cancels_... would be red
