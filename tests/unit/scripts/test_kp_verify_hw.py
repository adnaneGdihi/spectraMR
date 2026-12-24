"""Tests for ``verify_hw.py``: Phase 5 memory per architecture and the fastMRI acquired-line reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from tests.unit.scripts.kp_verify_helpers import (
    REPO,
    install_stubs,
    load,
    sacct_line,
    write_jobs,
    write_json,
)

vm, hw, core = load("verify_model"), load("verify_hw"), load("program_core")


def ctx(tmp_path: Path) -> object:
    return vm.VCtx(out=str(tmp_path / "out"), repo=str(REPO), uid=1000)


def args(**kw) -> argparse.Namespace:
    return argparse.Namespace(**{"batch": 4, "gpu_total_gib": None, **kw})


def stems() -> list[str]:
    arms = [Path(x).stem for x in core.arms_in(str(REPO), core.PHASE5_DIR)]
    return [s for s in arms if core.PHASE5_COPY.sub("", s) == s]


def write_all(
    tmp_path: Path,
    *,
    gpu="Tesla V100-SXM2-32GB",
    off=12.0,
    on=6.0,
    batch=4,
    config="",
    oom_off=False,
) -> None:
    for stem in stems():
        runs = [
            {
                "checkpointing": False,
                **({"oom": True, "peak_bytes": 1} if oom_off else {"peak_gib": off}),
            },
            {"checkpointing": True, "peak_gib": on},
        ]
        write_json(
            tmp_path / "out" / "phase5_memory" / f"mem_{stem}.json",
            {"gpu": gpu, "batch": batch, "config": config, "runs": runs},
        )


@pytest.fixture(autouse=True)
def _stubs(tmp_path: Path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)


def test_one_item_per_architecture_and_a_fit_passes(tmp_path: Path) -> None:
    write_all(tmp_path)
    items = hw.phase5_memory(ctx(tmp_path), args())
    assert [i.name for i in items] == [f"mem_{s}" for s in stems()] and len(items) >= 1
    assert all(
        i.verdict == vm.PASS and "fits at batch 4" in i.detail and "V100" in i.detail for i in items
    )


def test_a_peak_over_ninety_percent_of_a_16gb_card_does_not_fit_but_says_checkpointing_would(
    tmp_path: Path,
) -> None:
    write_all(tmp_path, gpu="Tesla V100-PCIE-16GB", off=14.9, on=7.0)
    item = hw.phase5_memory(ctx(tmp_path), args())[0]
    assert (
        item.verdict == vm.FAIL
        and "does not fit at batch 4" in item.detail
        and "fits with checkpointing on" in item.detail
    )
    assert "ckpt off 14.9 GiB" in item.detail and "ckpt on 7 GiB" in item.detail


def test_an_oom_run_does_not_fit(tmp_path: Path) -> None:
    write_all(tmp_path, oom_off=True)
    assert hw.phase5_memory(ctx(tmp_path), args())[0].verdict == vm.FAIL


def test_the_arms_declared_checkpointing_decides_which_run_counts(tmp_path: Path) -> None:
    cfg = tmp_path / "arm.yaml"
    cfg.write_text("optimization:\n  gradient:\n    enable_checkpointing: true\n")
    write_all(tmp_path, gpu="Tesla V100-PCIE-16GB", off=14.9, on=7.0, config=str(cfg))
    assert hw.phase5_memory(ctx(tmp_path), args())[0].verdict == vm.PASS


def test_a_gpu_name_without_a_size_is_missing_until_the_total_is_given_and_a_non_v100_warns(
    tmp_path: Path,
) -> None:
    write_all(tmp_path, gpu="NVIDIA RTX 6000 Ada Generation")
    assert hw.phase5_memory(ctx(tmp_path), args())[0].verdict == vm.MISSING
    item = hw.phase5_memory(ctx(tmp_path), args(gpu_total_gib=48))[0]
    assert (
        item.verdict == vm.PASS
        and "WARN: GPU is NVIDIA RTX 6000 Ada Generation, not a V100" in item.detail
    )


def test_a_run_at_another_batch_fails_and_a_missing_json_is_missing(tmp_path: Path) -> None:
    write_all(tmp_path, batch=2)
    assert hw.phase5_memory(ctx(tmp_path), args())[0].verdict == vm.FAIL
    (tmp_path / "out" / "phase5_memory" / f"mem_{stems()[0]}.json").unlink()
    assert hw.phase5_memory(ctx(tmp_path), args())[0].verdict == vm.MISSING


@pytest.mark.parametrize(("state", "want"), [("OUT_OF_MEMORY", vm.FAIL), ("RUNNING", vm.RUNNING)])
def test_a_fitting_memory_json_from_an_older_job_does_not_pass_while_the_newest_is_not_completed(
    tmp_path: Path, monkeypatch, state: str, want: str
) -> None:
    write_all(tmp_path)
    name = f"mem_{stems()[0]}"
    write_jobs(tmp_path / "out", [(name, "100"), (name, "200")])
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("100", "kp", "COMPLETED") + sacct_line("200", "kp", state, "1:0"),
    )
    items = hw.phase5_memory(ctx(tmp_path), args())
    assert items[0].verdict == want and f"{name}#200" in items[0].detail
    assert all(i.verdict == vm.PASS for i in items[1:])


ARM = "experiments/inprogress/kspace_filling_fastmri_brain/a.yaml"


def lines_report(below=(), threshold=20, splits=True, exact=True, arm=ARM) -> dict:
    return {
        "arm": arm,
        "threshold": {"threshold": threshold},
        "below_threshold": [{"split": "train", "volume": v, "acquired": n} for v, n in below],
        "splits": {"train": {"min": 25, "volumes": 3}} if splits else {},
        "unreadable": [],
        "count_is_exact": exact,
    }


def lines_dir(tmp_path: Path, arm: str = ARM) -> Path:
    return tmp_path / "out" / "fastmri_lines" / Path(arm).stem


def test_fastmri_lines_pass_fail_with_the_list_and_inconclusive(tmp_path: Path) -> None:
    d = lines_dir(tmp_path)
    write_json(d / "raw.json", lines_report())
    write_json(d / "delivered.json", lines_report(below=[("file_a", 12), ("file_b", 15)]))
    raw, delivered = hw.fastmri_lines(ctx(tmp_path), args(arm=ARM))
    assert raw.verdict == vm.PASS and "no volume below 20" in raw.detail
    assert (
        delivered.verdict == vm.FAIL
        and "2 volume(s)" in delivered.detail
        and "file_a=12" in delivered.detail
    )
    write_json(d / "raw.json", lines_report(threshold=None, splits=False))
    assert hw.fastmri_lines(ctx(tmp_path), args(arm=ARM))[0].verdict == vm.MISSING


def test_fastmri_lines_missing_reports_are_missing(tmp_path: Path) -> None:
    items = hw.fastmri_lines(ctx(tmp_path), args(arm=ARM))
    assert [i.verdict for i in items] == [vm.MISSING, vm.MISSING]
    assert all(f"--arm {ARM}" in i.next for i in items)
    (none,) = hw.fastmri_lines(ctx(tmp_path), args(arm=None))
    assert none.verdict == vm.MISSING


def test_fastmri_lines_a_report_written_for_another_arm_fails(tmp_path: Path) -> None:
    d = lines_dir(tmp_path)
    write_json(d / "raw.json", lines_report(arm="experiments/other/a.yaml"))
    write_json(d / "delivered.json", lines_report(arm=f"{REPO}/{ARM}"))
    raw, delivered = hw.fastmri_lines(ctx(tmp_path), args(arm=ARM))
    assert raw.verdict == vm.FAIL and "experiments/other/a.yaml" in raw.detail
    assert delivered.verdict == vm.PASS  # an absolute path to the same arm is the same arm


def test_fastmri_lines_without_arm_checks_every_arm_directory(tmp_path: Path) -> None:
    other = "experiments/inprogress/kspace_filling_fastmri_brain/b.yaml"
    for arm in (ARM, other):
        for src in ("raw", "delivered"):
            write_json(lines_dir(tmp_path, arm) / f"{src}.json", lines_report(arm=arm))
    write_json(lines_dir(tmp_path, other) / "raw.json", lines_report(arm=ARM))
    items = hw.fastmri_lines(ctx(tmp_path), args(arm=None))
    assert [(i.name, i.verdict) for i in items] == [
        ("fastmri_lines/a/raw", vm.PASS),
        ("fastmri_lines/a/delivered", vm.PASS),
        ("fastmri_lines/b/raw", vm.FAIL),
        ("fastmri_lines/b/delivered", vm.PASS),
    ]


def test_fastmri_lines_a_stale_pass_is_failed_by_its_arms_newest_job_only(
    tmp_path: Path, monkeypatch
) -> None:
    for src in ("raw", "delivered"):
        write_json(lines_dir(tmp_path) / f"{src}.json", lines_report())
    write_jobs(tmp_path / "out", [("fastmri_lines_a", "100"), ("fastmri_lines_b", "200")])
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("100", "kp", "COMPLETED") + sacct_line("200", "kp", "FAILED", "1:0"),
    )
    assert [i.verdict for i in hw.fastmri_lines(ctx(tmp_path), args(arm=ARM))] == [vm.PASS] * 2
    write_jobs(tmp_path / "out", [("fastmri_lines_a", "100"), ("fastmri_lines_a", "300")])
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("100", "kp", "COMPLETED") + sacct_line("300", "kp", "PENDING"),
    )
    assert [i.verdict for i in hw.fastmri_lines(ctx(tmp_path), args(arm=ARM))] == [vm.PENDING] * 2


@pytest.mark.parametrize("state", ["FAILED", "COMPLETED"])
def test_fastmri_lines_a_job_exiting_1_below_threshold_keeps_both_reports_verdicts(
    tmp_path: Path, monkeypatch, state: str
) -> None:
    # Exit 1 is the step's own "a volume is below the threshold": the reports decide, not sacct.
    write_json(lines_dir(tmp_path) / "raw.json", lines_report())
    write_json(lines_dir(tmp_path) / "delivered.json", lines_report(below=[("file_a", 12)]))
    write_jobs(tmp_path / "out", [("fastmri_lines_a", "100")])
    install_stubs(tmp_path, monkeypatch, sacct_line("100", "kp", state, "1:0"))
    raw, delivered = hw.fastmri_lines(ctx(tmp_path), args(arm=ARM))
    assert raw.verdict == vm.PASS
    assert delivered.verdict == vm.FAIL and "file_a=12" in delivered.detail
