import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.plotters import get
from spectramr.infrastructure.reporting.plotters.mri_specific import (  # noqa: F401
    kspace_error_spectrum,
)


def test_kspace_error_spectrum_renders(tmp_path):
    cases = [{
        "prediction": np.random.rand(64, 64).astype(np.float32),
        "target": np.random.rand(64, 64).astype(np.float32),
        "rank": "median", "metrics": {}, "case_id": "s0",
    }]
    out = tmp_path / "kspace_error_spectrum.pdf"
    res = get("kspace_error_spectrum")(pd.DataFrame(), out, cases=cases,
                                       formats=("pdf",), dpi=150)
    assert res is not None and res.exists()


def test_extra_cases_are_told_apart(tmp_path, monkeypatch):
    """Every stored case past best/median/worst was drawn as "case"."""
    figs = []
    real = kspace_error_spectrum.save_figure
    monkeypatch.setattr(
        kspace_error_spectrum,
        "save_figure",
        lambda fig, *a, **k: (figs.append(fig), real(fig, *a, **k))[1],
    )
    img = np.random.default_rng(0).random((16, 16)).astype(np.float32)
    cases = [
        {"prediction": img, "target": img * 0.9, "rank": rank} for rank in ("best", "case", "case")
    ]
    kspace_error_spectrum.make(
        pd.DataFrame(), tmp_path / "k.pdf", cases=cases, formats=("pdf",), dpi=72
    )
    labels = [t.get_text() for t in figs[0].axes[0].get_legend().get_texts()]
    assert labels == ["best", "case 2", "case 3"]
