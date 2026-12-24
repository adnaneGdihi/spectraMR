"""The per-artifact flatteners split out of ``aggregator``."""

from __future__ import annotations

import json

from spectramr.infrastructure.reporting.aggregator_flatten import (
    _flatten_final_metrics,
    _melt_metrics_csv,
)


def test_a_missing_csv_melts_to_an_empty_frame(tmp_path):
    assert _melt_metrics_csv(tmp_path / "absent.csv", "train", "r", "m").empty


def test_final_metrics_become_best_and_final_rows(tmp_path):
    path = tmp_path / "final_metrics.json"
    path.write_text(json.dumps({"best": {"psnr_best": 30.0}, "final_loss": 0.2}))
    frame = _flatten_final_metrics(path, "r", "m")
    assert set(frame["split"]) == {"best", "final"}
    assert "psnr" in set(frame["metric"])


def test_seed_stamp_columns_are_not_melted_into_metrics(tmp_path):
    csv = tmp_path / "validation_metrics.csv"
    csv.write_text("iteration,val_psnr,seed,split_seed,seed_rule_version,determinism\n1,20.0,0,42,1.b2,warn\n")
    frame = _melt_metrics_csv(csv, "val", "r", "m")
    assert set(frame["metric"]) == {"val_psnr"}
