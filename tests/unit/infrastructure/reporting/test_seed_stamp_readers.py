"""Readers that treat non-id CSV columns as metrics must skip the seed-stamp columns."""

from __future__ import annotations

import pandas as pd

from spectramr.core.seeding import SEED_STAMP_COLUMNS
from spectramr.infrastructure.reporting.hub.harvest import _columns as hub_columns
from spectramr.infrastructure.reporting.interactive import figures
from spectramr.infrastructure.reporting.per_case import per_case_rows
from spectramr.infrastructure.reporting.per_slice import read_pass
from spectramr.infrastructure.reporting.plotters.qc import _strip_series
from spectramr.pipelines.test_pass_rows import final_eval_from_rows
from spectramr.pipelines.training.best_metrics import _fold_best_from_csv

_STAMP = {"seed": 7, "split_seed": 42, "seed_rule_version": "1.b2", "determinism": "warn"}


def _stamped(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{**r, **_STAMP} for r in rows])


def test_the_stamp_column_names_are_the_four_the_writers_emit():
    assert set(SEED_STAMP_COLUMNS) == set(_STAMP)


def test_hub_curves_columns():
    df = _stamped([{"iteration": 1, "val_psnr": 20.0}, {"iteration": 2, "val_psnr": 21.0}])
    assert not set(hub_columns(df, "iteration", None)) & set(SEED_STAMP_COLUMNS)


def test_interactive_series_from_wide():
    df = _stamped([{"case_id": "a", "psnr": 20.0}, {"case_id": "b", "psnr": 22.0}])
    assert set(figures._series_from_wide(df)) == {"psnr"}


def test_qc_strip_series_from_wide():
    df = _stamped([{"case_id": "a", "psnr": 20.0}, {"case_id": "b", "psnr": 22.0}])
    assert set(_strip_series._series_from_wide(df)) == {"psnr"}


def test_per_case_rows_melt_only_metrics():
    df = _stamped([{"case_id": "a", "step": 1, "psnr": 20.0}])
    long = per_case_rows(df)
    assert set(long["metric"]) <= {"psnr"} and not long.empty


def test_per_slice_metric_columns(tmp_path):
    row = {
        "iteration": 1,
        "n_samples": 1,
        "subject_id": "s",
        "contrast": "c",
        "slice_index": 0,
        "repetition_group": "",
        "psnr": 20.0,
    }
    path = tmp_path / "validation_batches.csv"
    _stamped([row]).to_csv(path, index=False)
    assert read_pass([path]).metric_columns == ["psnr"]


def test_test_pass_rows_skip_stamps(tmp_path):
    path = tmp_path / "validation_batches.csv"
    _stamped(
        [{"iteration": 1, "batch_index": 0, "n_samples": 1, "subject_id": "s", "psnr": 20.0}]
    ).to_csv(path, index=False)
    assert set(final_eval_from_rows(path)) == {"psnr"}


def test_best_metrics_skip_stamps(tmp_path):
    path = tmp_path / "training_metrics.csv"
    _stamped([{"iteration": 1, "val_psnr": 20.0}]).to_csv(path, index=False)
    summary: dict[str, float] = {}
    _fold_best_from_csv(path, None, summary)
    assert not any(any(c in k for c in SEED_STAMP_COLUMNS) for k in summary)
    assert any("psnr" in k for k in summary)
