"""Example frames and kwargs for every registered table in the rendered catalog.

Split out of :mod:`spectramr.infrastructure.reporting.catalog.registry`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from spectramr.core.seed_draws import fixture_rng

from ..learning_curve import N_COLUMN, SEED_COLUMN, TARGET_COLUMN
from .examples_frames import make_metric_frame
from .examples_long import make_long_metrics_df
from .examples_payloads import make_cohort_dict

__all__ = ["TABLE_EXAMPLES", "make_few_shot_df"]


def make_few_shot_df() -> pd.DataFrame:
    """Final validation PSNR of an F8 cohort: one target site, n in {1, 5, 20}, three seeds."""
    rng = fixture_rng(0)
    rows = [
        {
            "run_id": f"f8_n{n}_seed{seed}",
            N_COLUMN: n,
            SEED_COLUMN: seed,
            TARGET_COLUMN: "site_b",
            "split": "val",
            "metric": "psnr",
            "step": 1000,
            "value": 28.0 + 1.5 * n**0.5 + float(rng.normal(0.0, 0.3)),
        }
        for n in (1, 5, 20)
        for seed in (0, 1, 2)
    ]
    return pd.DataFrame(rows)


TABLE_EXAMPLES: dict[str, tuple[Any, Any]] = {
    "tab_2_1_main_results": (make_metric_frame, dict),
    "tab_2_2_ablation": (
        make_metric_frame,
        lambda: {"primary_metric": "psnr", "full_method": "full"},
    ),
    "tab_2_3_hyperparameters": (
        make_long_metrics_df,
        lambda: {
            "hyperparameters": [
                {
                    "name": "learning rate",
                    "distribution": "log-uniform",
                    "range": "1e-5 - 1e-3",
                    "final": "2e-4",
                    "criterion": "val PSNR",
                },
                {
                    "name": "batch size",
                    "distribution": "choice",
                    "range": "{2, 4, 8}",
                    "final": "4",
                    "criterion": "val PSNR",
                },
            ]
        },
    ),
    "tab_2_4_dataset_descriptor": (make_long_metrics_df, lambda: {"cohort": make_cohort_dict()}),
    "tab_run_summary": (make_long_metrics_df, dict),
    "tab_few_shot_learning_curve": (make_few_shot_df, dict),
}
