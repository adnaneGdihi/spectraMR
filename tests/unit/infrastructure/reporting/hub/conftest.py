"""A synthetic campaigns tree with the files a finished run writes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def write_run(
    cdir: Path,
    name: str,
    *,
    run_id: str | None = None,
    success: bool = True,
    acceleration: float | None = 4,
    pattern: str | None = "equispaced",
    psnr: float | None = 30.0,
    ended: str = "2026-11-01T00:00:00+00:00",
) -> Path:
    run = cdir / name
    (run / "logs").mkdir(parents=True)
    summary = {
        "run_id": run_id or name,
        "success": success,
        "duration_sec": 7200,
        "hardware": {"gpu_types": {"V100": 1}},
        "model_type": "unet",
    }
    if not success:
        summary["error"] = "CUDA out of memory"
    (run / "run_summary.json").write_text(json.dumps(summary))
    kw = {"acceleration": acceleration} if acceleration is not None else {}
    if pattern:
        kw["pattern"] = pattern
    cfg = {
        "data": {"processing": {"transforms": [{"name": "mask", "kwargs": kw}]}},
        "training": {"output_dir": f"/scratch/{name}"},
        "metadata": {"description": f"{name} arm", "hypothesis": "it helps"},
    }
    (run / "resolved_config.json").write_text(json.dumps(cfg))
    (run / "logs" / "training_metrics.csv").write_text("iteration,epoch,loss\n1,0,1.0\n2,0,0.5\n")
    (run / "logs" / "validation_metrics.csv").write_text("iteration,val_psnr\n2,28.0\n")
    figs = run / "report" / "figures"
    figs.mkdir(parents=True)
    for suffix in (".png", ".pdf"):
        (figs / f"fig_1_2_learning_curves{suffix}").write_bytes(b"x")
    for kind in ("real", "fake"):
        imgs = run / "logs" / "metrics" / f"{kind}_images"
        imgs.mkdir(parents=True)
        (imgs / f"validation_epoch002_step000100_t_{kind}_000.png").write_bytes(b"x")
    if psnr is not None:
        inf = run / "inference"
        (inf / "test").mkdir(parents=True)
        metrics = {"val_psnr": psnr, "val_ssim": 0.9}
        (inf / "test_metrics.json").write_text(json.dumps({"metrics": metrics, "split": "test"}))
        (inf / "run_summary.json").write_text(json.dumps({"ended_at": ended}))
        (inf / "test" / "per_slice_metrics.csv").write_text(
            "subject_id,contrast,file_id,slice_index,val_psnr\ns1,T1,f1,0,29.5\ns1,T1,f1,1,30.5\n"
        )
    return run


@pytest.fixture
def campaigns(tmp_path: Path) -> Path:
    root = tmp_path / "campaigns"
    a = root / "camp_a"
    write_run(a, "arm_r4", psnr=30.0)
    write_run(a, "arm_r8", acceleration=8, pattern=None, psnr=27.0)
    write_run(a, "arm_crash", success=False, psnr=None)
    (a / "campaign_state.json").write_text(
        json.dumps(
            {
                "description": "R sweep",
                "experiments": [
                    {"output_dir": "x/arm_r4", "status": "completed", "role": "baseline"},
                    {"name": "arm_r8", "status": "completed", "role": "variant"},
                    {"output_dir": "x/arm_lost", "status": "running"},
                ],
            }
        )
    )
    comp = a / "comparison" / "data"
    comp.mkdir(parents=True)
    (comp / "metrics_long.csv").write_text(
        "arm,phase,metric,mean\narm_r4,test,psnr,30\narm_r8,test,psnr,27\n"
    )
    write_run(root / "camp_a_cancelled_1", "old_arm", psnr=None)
    write_run(root / "debug_smoke_test", "smoke_arm", psnr=None)
    # The nested mirror re-inferred arm_r4 later: its value must win.
    write_run(root / "campaigns" / "camp_a", "arm_r4", psnr=31.0, ended="2026-11-15T00:00:00+00:00")
    return root
