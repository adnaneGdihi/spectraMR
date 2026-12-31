"""Tissues are told apart, and several scans at one step are summarised."""

import pandas as pd

from spectramr.infrastructure.reporting.plotters import bloch_consistency_residual


def _capture(monkeypatch, module, name="save_figure"):
    figs = []
    real = getattr(module, name)
    monkeypatch.setattr(
        module, name, lambda fig, *a, **k: (figs.append(fig), real(fig, *a, **k))[1]
    )
    return figs


def test_one_line_and_one_colour_per_tissue(tmp_path, monkeypatch):
    figs = _capture(monkeypatch, bloch_consistency_residual, "save_plot")
    df = pd.DataFrame(
        {"tissue": t, "step": s, "bloch_eq_residual": 1.0 / (s + 1) + 0.01 * scan}
        for t in ("WM", "GM", "CSF", "fat")
        for s in range(5)
        for scan in range(3)
    )
    bloch_consistency_residual.make(df, tmp_path / "b.pdf", formats=("pdf",), dpi=72)
    lines = figs[0].axes[0].lines
    assert len(lines) == 4 and len({line.get_color() for line in lines}) == 4
    assert all(len(line.get_xdata()) == 5 for line in lines)  # one median per step
