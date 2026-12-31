"""Render tests for the loss-decomposition stack (fig_1_3).

Paired with the 2026-07-01 clarity pass (pretty legend labels).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from spectramr.infrastructure.reporting.plotters import loss_decomposition


def _frame() -> pd.DataFrame:
    # component metrics must contain the component_keyword ("loss") in their
    # names — that is how the plotter tells components from other metrics
    rows = []
    for step in range(0, 50, 10):
        for metric, val in (("l1_loss", 0.5), ("adversarial_loss", 0.2),
                            ("loss", 0.7)):
            rows.append({"run_id": "r0", "method": "ours", "metric": metric,
                         "value": val / (1 + step / 10), "split": "train",
                         "step": step})
    return pd.DataFrame(rows)


def test_loss_decomposition_renders(tmp_path):
    out = tmp_path / "decomp.pdf"
    res = loss_decomposition.make(_frame(), out, formats=("pdf",), dpi=150)
    assert res is not None and res.exists() and res.stat().st_size > 0


def test_loss_decomposition_total_on_empty_frame(tmp_path):
    assert loss_decomposition.make(pd.DataFrame(), tmp_path / "d.pdf") is None


def test_loss_decomposition_none_without_components(tmp_path):
    df = _frame()
    df = df[df["metric"] == "loss"]  # total only, nothing to stack
    assert loss_decomposition.make(df, tmp_path / "d.pdf") is None


def _capture(monkeypatch, module, name="save_figure"):
    figs = []
    real = getattr(module, name)
    monkeypatch.setattr(module, name, lambda fig, *a, **k: (figs.append(fig), real(fig, *a, **k))[1])
    return figs


def _terms(**values):
    return pd.DataFrame(
        {"run_id": "r", "method": "m", "metric": m, "value": v, "split": "train", "step": s}
        for m, v in values.items()
        for s in range(5)
    )


def _legend(fig):
    return [t.get_text() for t in fig.legends[0].get_texts()]


def test_counters_and_totals_are_not_stacked(tmp_path, monkeypatch):
    figs = _capture(monkeypatch, loss_decomposition)
    df = _terms(loss=3.0, g_total_loss=3.0, l1_loss=2.0, ssim_loss=1.0, loss_nonfinite_substitutions=9.0)
    loss_decomposition.make(df, tmp_path / "d.pdf", formats=("pdf",), dpi=72)
    assert _legend(figs[0]) == ["l1 loss", "ssim loss", "logged total"]


def test_a_negative_term_is_drawn_as_a_line(tmp_path, monkeypatch):
    figs = _capture(monkeypatch, loss_decomposition)
    df = _terms(l1_loss=2.0, adversarial_loss=-1.0)
    loss_decomposition.make(df, tmp_path / "d.pdf", formats=("pdf",), dpi=72)
    assert not figs[0].axes[0].collections and len(figs[0].axes[0].lines) == 3
