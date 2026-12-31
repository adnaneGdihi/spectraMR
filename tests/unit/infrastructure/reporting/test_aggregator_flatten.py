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


def test_the_training_total_reads_as_loss_across_old_and_new_rows(tmp_path):
    csv = tmp_path / "training_metrics.csv"
    csv.write_text("iteration,g_total_loss,loss\n1,0.5,0.5\n2,0.4,\n")
    frame = _melt_metrics_csv(csv, "train", "r", "m")
    assert set(frame["metric"]) == {"loss"}
    assert list(frame["value"]) == [0.5, 0.4]


def test_the_hub_curves_name_the_training_total_loss(tmp_path):
    from spectramr.infrastructure.reporting.hub.harvest import curves

    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "training_metrics.csv").write_text("iteration,g_total_loss\n1,0.5\n")
    found = curves(tmp_path)
    assert found is not None and found["train"]["loss"] == [0.5]
