"""Tests for ``verify_status.py``, ``verify_slurm.py`` and ``verify_states.py``: jobs.tsv joined with stub ``sacct``, failures and the reaper signature."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.scripts.kp_verify_helpers import install_stubs, sacct_line, write_jobs, write_log

vm, vs, vst = (
    __import__("tests.unit.scripts.kp_verify_helpers", fromlist=["load"]).load(n)
    for n in ("verify_model", "verify_slurm", "verify_status")
)
UID = 1000


def ctx(tmp_path: Path) -> object:
    return vm.VCtx(out=str(tmp_path / "out"), uid=UID)


def by_name(items, needle: str):
    return next(i for i in items if needle in i.name)


def test_every_verdict_is_reached_from_sacct_states(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "out"
    write_jobs(
        out,
        [
            ("preflight_smoke", "101"),
            ("preflight_audit", "102"),
            ("preflight_gate", "103"),
            ("phase0_seed_spread", "104"),
            ("p21", "105"),
        ],
    )
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("101", "kp_preflight_smoke", "COMPLETED")
        + sacct_line("102", "kp_preflight_audit", "FAILED", "1:0")
        + sacct_line("103", "kp_preflight_gate", "PENDING", "0:0", "None assigned")
        + sacct_line("104", "kp_phase0_seed_spread", "RUNNING"),
    )
    items = vst.status(ctx(tmp_path))
    got = {i.name.split("#")[0]: i for i in items}
    assert got["preflight/preflight_smoke"].verdict == vm.PASS
    assert got["preflight/preflight_audit"].verdict == vm.FAIL
    assert f"tail -n 40 {out}/preflight_audit_102.log" in got["preflight/preflight_audit"].detail
    assert got["preflight/preflight_gate"].verdict == vm.PENDING
    assert got["phase0/phase0_seed_spread"].verdict == vm.RUNNING
    assert got["phase2/p21"].verdict == vm.MISSING
    assert vm.exit_code(items) == 1


@pytest.mark.parametrize(
    ("state", "tag", "resubmit_fixes"),
    [
        ("TIMEOUT", "TIMEOUT", True),
        ("NODE_FAIL", "NODE_FAIL", True),
        ("OUT_OF_MEMORY", "OUT_OF_MEMORY", False),
        ("FAILED", "FAILED", False),
    ],
)
def test_failure_states_are_named_and_say_whether_a_resubmission_fixes_them(
    tmp_path, monkeypatch, state, tag, resubmit_fixes
) -> None:
    write_jobs(tmp_path / "out", [("preflight_audit", "102")])
    install_stubs(tmp_path, monkeypatch, sacct_line("102", "kp_preflight_audit", state, "1:0"))
    (item,) = vst.status(ctx(tmp_path))
    assert item.verdict == vm.FAIL and item.detail.startswith(tag)
    assert item.next.startswith("$K preflight") == resubmit_fixes


def test_idle_gpu_reaper_is_recognised_by_an_outside_cancel_and_no_traceback(
    tmp_path, monkeypatch
) -> None:
    out = tmp_path / "out"
    write_jobs(out, [("preflight_smoke", "101")])
    write_log(out, "preflight_smoke", "101", "epoch 1\nTerminated\n")
    install_stubs(
        tmp_path, monkeypatch, sacct_line("101", "kp_preflight_smoke", "CANCELLED by 0", "0:15")
    )
    (item,) = vst.status(ctx(tmp_path))
    assert item.verdict == vm.FAIL and "REAPER" in item.detail and "idle-GPU reaper" in item.detail
    assert "Terminated in the log" in item.detail
    assert f"tail -n 40 {out}/preflight_smoke_101.log" in item.next
    assert "starved loader" in item.detail


def test_a_cancel_with_a_traceback_in_the_log_is_not_called_the_reaper(
    tmp_path, monkeypatch
) -> None:
    out = tmp_path / "out"
    write_jobs(out, [("preflight_smoke", "101")])
    write_log(
        out, "preflight_smoke", "101", "Traceback (most recent call last):\n  File x\nValueError\n"
    )
    install_stubs(
        tmp_path, monkeypatch, sacct_line("101", "kp_preflight_smoke", "CANCELLED by 0", "0:15")
    )
    (item,) = vst.status(ctx(tmp_path))
    assert "REAPER" not in item.detail and "traceback" in item.detail


def test_a_cancel_by_your_own_uid_is_not_the_reaper(tmp_path, monkeypatch) -> None:
    write_jobs(tmp_path / "out", [("preflight_smoke", "101")])
    install_stubs(
        tmp_path, monkeypatch, sacct_line("101", "kp_preflight_smoke", f"CANCELLED by {UID}", "0:0")
    )
    (item,) = vst.status(ctx(tmp_path))
    assert "by you" in item.detail and "REAPER" not in item.detail


def test_a_cancel_the_driver_recorded_is_its_own_cleanup(tmp_path, monkeypatch) -> None:
    write_jobs(
        tmp_path / "out", [("preflight_smoke", "101"), ("preflight_smoke", "101", "cancelled")]
    )
    install_stubs(
        tmp_path, monkeypatch, sacct_line("101", "kp_preflight_smoke", "CANCELLED by 0", "0:15")
    )
    (item,) = vst.status(ctx(tmp_path))
    assert "cancelled by the driver's own cleanup" in item.detail and "REAPER" not in item.detail


def test_array_tasks_are_summarised_and_one_failed_task_fails_the_job(
    tmp_path, monkeypatch
) -> None:
    write_jobs(tmp_path / "out", [("p2_discover", "200")])
    install_stubs(
        tmp_path,
        monkeypatch,
        "".join(
            sacct_line(f"200_{i}", "kp", s)
            for i, s in enumerate(["COMPLETED", "COMPLETED", "FAILED"])
        )
        + sacct_line("200_[3-4]", "kp", "PENDING"),
    )
    (item,) = vst.status(ctx(tmp_path))
    assert item.verdict == vm.FAIL and "5 tasks: 2 COMPLETED, 1 FAILED, 2 PENDING" in item.detail


def test_the_newest_run_of_a_step_decides_and_the_old_one_is_counted(tmp_path, monkeypatch) -> None:
    write_jobs(tmp_path / "out", [("preflight_audit", "102"), ("preflight_audit", "202")])
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("102", "kp", "FAILED", "1:0") + sacct_line("202", "kp", "COMPLETED"),
    )
    (item,) = vst.status(ctx(tmp_path))
    assert (
        item.verdict == vm.PASS
        and "1 older run(s) superseded" in item.detail
        and item.name.endswith("#202")
    )


def test_no_jobs_tsv_is_missing_with_the_first_step_as_next(tmp_path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)
    (item,) = vst.status(ctx(tmp_path))
    assert item.verdict == vm.MISSING and item.next == "$K preflight"


def test_a_failing_sacct_is_missing_not_a_crash_and_uses_an_explicit_window(
    tmp_path, monkeypatch
) -> None:
    write_jobs(tmp_path / "out", [("preflight_smoke", "101")])
    stub = install_stubs(tmp_path, monkeypatch)
    (stub / "sacct.fail").write_text("sacct: error: slurm_persist_conn_open: Connection refused\n")
    (item,) = vst.status(ctx(tmp_path))
    assert item.verdict == vm.MISSING and "sacct failed" in item.detail
    assert (
        "-S now-30days" in (stub / "sacct.log").read_text()
        and "-X -P -n" in (stub / "sacct.log").read_text()
    )


def test_missing_item_turns_a_pending_job_into_pending_and_a_failed_one_into_fail(
    tmp_path, monkeypatch
) -> None:
    write_jobs(tmp_path / "out", [("preflight_gate", "103")])
    install_stubs(tmp_path, monkeypatch, sacct_line("103", "kp", "PENDING"))
    v = ctx(tmp_path)
    assert vst.missing_item(v, "x", "preflight", "the file", "$K preflight").verdict == vm.PENDING
    v2 = vm.VCtx(out=v.out, uid=UID)
    install_stubs(tmp_path, monkeypatch, sacct_line("103", "kp", "FAILED", "1:0"))
    assert vst.missing_item(v2, "x", "preflight", "the file", "$K preflight").verdict == vm.FAIL


@pytest.mark.parametrize(
    ("state", "exit_", "reaper"),
    [
        (f"CANCELLED by {UID}", "0:15", False),
        ("CANCELLED by 0", "0:15", True),
        ("CANCELLED by 0", "0:0", True),
        ("CANCELLED", "0:15", True),
        ("CANCELLED", "0:0", False),
    ],
)
def test_the_reaper_needs_a_known_outside_canceller_or_the_signal_when_none_is_known(
    tmp_path, monkeypatch, state, exit_, reaper
) -> None:
    write_jobs(tmp_path / "out", [("preflight_smoke", "101")])
    install_stubs(tmp_path, monkeypatch, sacct_line("101", "kp_preflight_smoke", state, exit_))
    (item,) = vst.status(ctx(tmp_path))
    assert ("REAPER" in item.detail) is reaper
    if state.endswith(str(UID)):
        assert "cancelled by you" in item.detail


@pytest.mark.parametrize(
    ("name", "cmd"),
    [
        ("p2_discover", "$K phase2 discover"),
        ("p21", "$K phase2 p21"),
        ("p22_axis", "$K phase2 p22"),
        ("p22", "$K phase2 p22"),
        ("p25cmp", "$K phase2 p25cmp --arm ARM --label LABEL"),
        ("zs_lines", "$K zero-shot --port <port YAML> --checkpoint <ckpt>"),
        ("fastmri_lines_a", "$K fastmri-lines --arm <fastMRI arm YAML>"),
        ("fastmri_lines", "$K fastmri-lines --arm <fastMRI arm YAML>"),
    ],
)
def test_each_job_maps_to_its_own_rerun_command(name: str, cmd: str) -> None:
    assert vs.rerun_cmd(name) == cmd


def test_an_unknown_phase2_name_never_maps_to_the_p25_inference_passes() -> None:
    assert "p25" not in vs.rerun_cmd("p29x") and "--arm" not in vs.rerun_cmd("p29x")


@pytest.mark.parametrize("name", ["zs_manifest", "zs_lines", "zs_run"])
def test_the_zero_shot_jobs_have_their_own_step(name: str) -> None:
    assert vs.step_of(name) == "zero-shot" and "zero-shot" in vs.STEPS


def test_missing_item_names_a_failed_zero_shot_line_gate(tmp_path, monkeypatch) -> None:
    write_jobs(tmp_path / "out", [("zs_lines", "105")])
    install_stubs(tmp_path, monkeypatch, sacct_line("105", "kp", "FAILED", "1:0"))
    item = vst.missing_item(ctx(tmp_path), "x", "zero-shot", "the line reports", "$K zero-shot")
    assert item.verdict == vm.FAIL and "zs_lines#105" in item.detail
    assert "$K zero-shot --port" in item.next
