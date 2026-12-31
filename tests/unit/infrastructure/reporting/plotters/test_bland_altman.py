import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.plotters import (
    bland_altman,
    get,
)


def test_bland_altman_renders(tmp_path):
    rng = np.random.default_rng(0)
    n = 50
    rows = []
    for s in range(n):
        ref = rng.uniform(0.5, 1.5)
        rows.append({"subject_id": f"s{s}", "method": "ours", "metric": "t2",
                     "value": ref + rng.normal(0, 0.05), "reference": ref, "split": "test"})
    out = tmp_path / "bland_altman.pdf"
    res = get("bland_altman")(pd.DataFrame(rows), out, metric="t2",
                              formats=("pdf",), dpi=150)
    assert res is not None and res.exists()


def test_bias_and_limits_are_written_beside_the_figure(tmp_path):
    frame = pd.DataFrame({"value": [1.0, 2.0, 4.0], "reference": [1.0, 1.0, 2.0]})
    bland_altman.make(frame, tmp_path / "b.pdf", formats=("pdf",), dpi=72)
    row = pd.read_csv(tmp_path / "b.scores.csv").iloc[0]
    assert row["n"] == 3 and row["bias"] == 1.0
    assert row["upper_limit"] - row["bias"] == row["bias"] - row["lower_limit"]
