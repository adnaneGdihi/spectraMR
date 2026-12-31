"""The Q-Q panel compares standardised residuals with the normal quantiles."""

import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.plotters import residual_diagnostics


def _capture(monkeypatch, module, name="save_figure"):
    figs = []
    real = getattr(module, name)
    monkeypatch.setattr(
        module, name, lambda fig, *a, **k: (figs.append(fig), real(fig, *a, **k))[1]
    )
    return figs


def test_normal_residuals_of_any_scale_follow_the_diagonal(tmp_path, monkeypatch):
    figs = _capture(monkeypatch, residual_diagnostics)
    target = np.linspace(0, 1, 400)
    noise = np.random.default_rng(0).normal(0.01, 0.02, 400)
    frame = pd.DataFrame({"predicted": target + noise, "target": target})
    residual_diagnostics.make(
        pd.DataFrame(), tmp_path / "r.pdf", predictions_df=frame, formats=("pdf",), dpi=72
    )
    theory, sample = figs[0].axes[1].collections[0].get_offsets().T
    assert abs(np.polyfit(theory, sample, 1)[0] - 1.0) < 0.05


def test_constant_residuals_do_not_divide_by_zero(tmp_path):
    frame = pd.DataFrame({"predicted": np.arange(8.0) + 1, "target": np.arange(8.0)})
    with np.errstate(all="raise"):
        residual_diagnostics.make(
            pd.DataFrame(), tmp_path / "r.pdf", predictions_df=frame, formats=("pdf",), dpi=72
        )
