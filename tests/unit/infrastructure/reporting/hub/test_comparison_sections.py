"""Comparison sections read only what ``report --compare`` wrote."""

from __future__ import annotations

import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.hub.comparison_sections import (
    contrast_title,
    figure_ids,
    headline_metrics,
    metric_sections,
    read_long,
)
from tests.utils.png_fixture import write_png


def _comparison(folder):
    (folder / "data").mkdir(parents=True)
    (folder / "figures").mkdir()
    for fid in ("cmp_mosaic", "fig_1_2_learning_curves", "zz_custom"):
        write_png(folder / "figures" / f"{fid}.png", np.zeros((32, 64, 3), np.uint8))
    rows = [
        ("a", "psnr", 30.0, "higher"),
        ("b", "psnr", 31.0, "higher"),
        ("a", "ssim", 0.9, "higher"),
        ("b", "ssim", 0.8, "higher"),
        ("a", "band_x", 1.0, "lower"),
        ("b", "band_x", 2.0, "lower"),
    ]
    pd.DataFrame(
        [
            {"arm": a, "phase": "val", "metric": m, "mean": v, "std": 0.1, "n": 4, "direction": d}
            for a, m, v, d in rows
        ]
    ).to_csv(folder / "data" / "metrics_long.csv", index=False)
    return folder


def test_headline_metrics_prefer_the_named_set():
    long_df = pd.DataFrame(
        [
            {"arm": "a", "phase": "val", "metric": m, "mean": 1.0, "direction": "higher"}
            for m in ("band_x", "ssim", "psnr")
        ]
    )
    assert headline_metrics(long_df, "val") == ["psnr", "ssim"]


def test_metric_sections_mark_the_baseline_row(tmp_path):
    folder = _comparison(tmp_path / "comparison")
    assert set(figure_ids(folder)) == {"cmp_mosaic", "fig_1_2_learning_curves", "zz_custom"}
    sections = {s.id: s for s in metric_sections(read_long(folder), "a")}
    assert {"leaderboard", "results"} <= sections.keys()
    assert "<tr class='base'><td>a</td>" in sections["results"].body


def test_contrast_title():
    assert contrast_title({"name": "x__vs__y"}) == "x vs y"
    assert contrast_title({}) is None
