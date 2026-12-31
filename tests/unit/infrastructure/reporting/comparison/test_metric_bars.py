"""Every acceleration group of the per-case panels keeps its label."""

import pandas as pd

from spectramr.infrastructure.reporting.comparison import load_arms, metric_bars

from ._runs import ACCELS, make_run


def test_every_acceleration_is_labelled(tmp_path, monkeypatch):
    """Tick thinning replaced the fixed ticks and left only the first group named."""
    runs = [make_run(tmp_path, "base"), make_run(tmp_path, "better", shift=1.0)]
    arms = load_arms(runs, labels=["base", "better"], with_images=False)
    figs = []
    real = metric_bars.save_figure
    monkeypatch.setattr(
        metric_bars, "save_figure", lambda fig, *a, **k: (figs.append(fig), real(fig, *a, **k))[1]
    )
    metric_bars.make(
        pd.DataFrame(), tmp_path / "m.pdf", arms=arms, baseline="base", formats=("pdf",), dpi=72
    )
    labels = [t.get_text() for t in figs[0].axes[0].get_xticklabels()]
    assert labels == [f"R = {r}" for r in ACCELS]
