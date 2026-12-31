import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.plotters import (
    get,
    significance_matrix,
)


def _frame():
    rng = np.random.default_rng(0)
    rows = []
    for method, mu in (("a", 30.0), ("b", 31.0), ("c", 33.0)):
        for s in range(30):
            rows.append({"method": method, "metric": "psnr", "subject_id": f"s{s}",
                         "value": float(rng.normal(mu, 1.0)), "split": "test"})
    return pd.DataFrame(rows)


def test_significance_matrix_renders(tmp_path):
    out = tmp_path / "significance_matrix.pdf"
    res = get("significance_matrix")(_frame(), out, metric="psnr",
                                     formats=("pdf",), dpi=150)
    assert res is not None and res.exists()


def _capture(monkeypatch, module, name="save_figure"):
    figs = []
    real = getattr(module, name)
    monkeypatch.setattr(module, name, lambda fig, *a, **k: (figs.append(fig), real(fig, *a, **k))[1])
    return figs


def test_an_untested_pair_is_not_reported_as_equal(tmp_path, monkeypatch):
    """A pair with one shared subject was entered as p = 1 and weakened every other test."""
    figs = _capture(monkeypatch, significance_matrix)
    rows = [("a", s, 30.0 + 0.1 * s) for s in range(8)]
    rows += [("b", s, 32.0 + 0.1 * s) for s in range(8)]
    rows += [("c", 0, 31.0)]
    df = pd.DataFrame(rows, columns=["method", "subject_id", "value"]).assign(metric="psnr")
    seen = []
    real = significance_matrix._stats.holm_bonferroni
    monkeypatch.setattr(
        significance_matrix._stats, "holm_bonferroni", lambda p: (seen.append(p), real(p))[1]
    )
    significance_matrix.make(df, tmp_path / "s.pdf", formats=("pdf",), dpi=72)
    texts = {t.get_text(): t.get_color() for t in figs[0].axes[0].texts}
    assert len(seen[0]) == 1 and "n/a" in texts
    assert texts["<0.001"] == "white"  # light text on the darkest cell
