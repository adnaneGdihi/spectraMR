"""Unit tests for the shared reporting comparison helpers.

Pin three contracts:

1. ``l1`` / ``psnr`` / ``ssim_simple`` return correct numerics on
   simple cases.
2. ``add_residual_panel`` returns a non-zero ``abs_max`` for a
   non-degenerate residual and writes a colorbar to the figure.
3. The per-case numbers go to a scores file, never onto the panels.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spectramr.infrastructure.reporting.plotters._comparison_helpers import (
    add_residual_histogram,
    add_residual_panel,
    case_scores,
    l1,
    psnr,
    ssim_simple,
    write_scores,
)


class TestNumericHelpers:
    def test_l1_zero_for_identical(self) -> None:
        x = np.random.RandomState(0).rand(8, 8)
        assert l1(x, x) == 0.0

    def test_psnr_inf_for_identical(self) -> None:
        x = np.random.RandomState(0).rand(8, 8)
        assert psnr(x, x) == float("inf")

    def test_psnr_decreases_with_noise(self) -> None:
        rng = np.random.RandomState(0)
        ref = rng.rand(16, 16).astype(np.float32)
        a = ref + 0.01 * rng.randn(16, 16)
        b = ref + 0.10 * rng.randn(16, 16)
        assert psnr(a, ref) > psnr(b, ref)

    def test_ssim_one_for_identical(self) -> None:
        x = np.random.RandomState(0).rand(8, 8)
        assert abs(ssim_simple(x, x) - 1.0) < 1e-6


class TestScores:
    def test_scores_hold_what_the_panels_used_to_print(self) -> None:
        x = np.random.RandomState(0).rand(8, 8)
        scores = case_scores(x + 0.1, x)
        assert set(scores) == {"psnr", "ssim_global", "l1", "bias", "residual_std"}
        assert abs(scores["bias"] - 0.1) < 1e-9 and scores["residual_std"] < 1e-9

    def test_scores_are_written_beside_the_figure(self, tmp_path) -> None:
        write_scores(tmp_path / "sub" / "fig.pdf", [{"case": "s0", "psnr": 30.0}])
        assert (tmp_path / "sub" / "fig.scores.csv").read_text().splitlines()[1] == "s0,30.0"
        write_scores(tmp_path / "none.pdf", [])
        assert not (tmp_path / "none.scores.csv").exists()


class TestPanelBuilders:
    def test_residual_panel_returns_abs_max(self) -> None:
        rng = np.random.RandomState(0)
        ref = rng.rand(16, 16).astype(np.float32)
        pred = ref + 0.05 * rng.randn(16, 16)
        fig, ax = plt.subplots(figsize=(2, 2))
        abs_max, residual = add_residual_panel(
            ax, pred, ref, title="t", fig=fig,
        )
        assert abs_max > 0
        assert residual.shape == ref.shape
        plt.close(fig)

    def test_residual_panel_handles_zero_residual(self) -> None:
        # When pred == ref the residual is identically zero
        x = np.zeros((8, 8))
        fig, ax = plt.subplots(figsize=(2, 2))
        abs_max, residual = add_residual_panel(ax, x, x, fig=fig)
        # Should not raise; abs_max defaults to a tiny floor
        assert abs_max > 0
        assert (residual == 0).all()
        plt.close(fig)

    def test_residual_histogram_renders(self) -> None:
        rng = np.random.RandomState(0)
        residual = rng.randn(32, 32) * 0.1
        fig, ax = plt.subplots(figsize=(2, 2))
        add_residual_histogram(ax, residual, title="hist")
        assert not ax.texts and ax.patches
        plt.close(fig)


class TestPlottersImportable:
    def test_sr_synthesis_kspace_failure_importable(self) -> None:
        from spectramr.infrastructure.reporting.plotters.failure_gallery import make as fg
        from spectramr.infrastructure.reporting.plotters.mri_specific.kspace_error_spectrum import (
            make as ksp,
        )
        from spectramr.infrastructure.reporting.plotters.mri_specific.sr_triptych import make as sr
        from spectramr.infrastructure.reporting.plotters.mri_specific.synthesis_c2c import (
            make as c2c,
        )
        for fn in (sr, c2c, ksp, fg):
            assert callable(fn)

    def test_sr_renders_on_synthetic(self, tmp_path) -> None:
        import pandas as pd

        from spectramr.infrastructure.reporting.plotters.mri_specific.sr_triptych import make
        rng = np.random.RandomState(0)
        cases = []
        for i in range(2):
            ref = rng.rand(32, 32).astype(np.float32)
            pred = ref + 0.05 * rng.randn(32, 32).astype(np.float32)
            lr = ref + 0.10 * rng.randn(32, 32).astype(np.float32)
            cases.append({"name": f"sub-{i}", "lr": lr, "pred": pred, "hr": ref})
        out = tmp_path / "sr.png"
        result = make(pd.DataFrame(), out, cases=cases)
        assert result is not None and result.exists()
