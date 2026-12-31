"""A tiny CPU ``run_training_pipeline`` run and its per-step losses (dummy model, synthetic data)."""

import csv
from pathlib import Path
from typing import Any

from spectramr.config.settings import TrainingSettings


def tiny_config(out: Path, *, iterations: int, seed: int = 0, save_interval: int = 3) -> Any:
    return TrainingSettings.settings_from_dict(
        {
            "run": {"seed": seed},
            "model": {
                "model_type": "dummy",
                "in_channels": 1,
                "out_channels": 1,
                "spatial_dims": 2,
            },
            "data": {
                "dataset_type": "synthetic",
                "sampling": {"patch_size": [16, 16, 1], "num_synthetic_samples": 8},
                "loader": {"batch_size": 1, "num_workers": 0},
                "domain": {"target_channels": 1},
            },
            "losses": {
                "policy": {"output_domain": "image"},
                "image_losses": [{"name": "l1", "weight": 1.0}],
                "reconstruction": {"warmup_iterations": 0},
            },
            "checkpoint": {"enabled": True, "save_interval": save_interval},
            "optimization": {},
            "logging": {"snapshots": {"enabled": False}, "intervals": {"log": 1}},
            "training": {
                "strategy_class": "reconstruction",
                "output_dir": str(out),
                "max_iterations": iterations,
                "device": "cpu",
            },
        }
    )


def run_tiny(out: Path, *, iterations: int, seed: int = 0, resume: bool = False) -> None:
    from spectramr.core.execution_ledger import ExecutionLedger
    from spectramr.pipelines import run_training_pipeline

    ExecutionLedger.begin_run()  # the ledger is per process; a second run in one test needs it
    config = tiny_config(out, iterations=iterations, seed=seed)
    run_training_pipeline(config, device="cpu", resume_path="auto" if resume else None)


def step_losses(out: Path) -> dict[int, float]:
    with (out / "logs" / "training_metrics.csv").open() as handle:
        return {int(r["iteration"]): float(r["g_total_loss"]) for r in csv.DictReader(handle)}
