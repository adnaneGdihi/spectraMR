"""A synthetic theta log and declared prior for the theta-prior audit figure."""

from __future__ import annotations

from typing import Any

import numpy as np

from spectramr.core.seed_draws import fixture_rng


def make_theta_example() -> dict[str, Any]:
    """Three epochs of draws from a uniform and a choice axis, with a ramp on the first."""
    rng = fixture_rng(5)
    prior = {
        "axes": {
            "noise": {"family": "uniform", "low": 1.0, "high": 2.0},
            "b0": {"family": "choice", "values": [1.0, 2.0], "weights": [3.0, 1.0]},
        }
    }
    edges = np.linspace(1.0, 2.0, 11)
    records = []
    for epoch in range(3):
        noise = rng.uniform(1.0, 2.0, 200)
        b0 = rng.choice([1.0, 2.0], 200, p=[0.75, 0.25])
        counts = {
            "noise": [0, *np.histogram(noise, edges)[0].tolist(), 0],
            "b0": [0, *np.histogram(b0, edges)[0].tolist(), 0],
        }
        records.append(
            {
                "epoch": epoch,
                "n_rows": 200,
                "partial": False,
                "axes": {k: {"edges": edges.tolist(), "counts": c} for k, c in counts.items()},
            }
        )
    return {"records": records, "prior": prior}
