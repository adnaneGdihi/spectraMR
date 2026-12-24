"""Weight spectra: the Hill exponent recovers a known power law; the reader skips what it should."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.infrastructure.reporting.weight_spectra import (
    MIN_DIM,
    hill_alpha,
    layer_spectra,
    summarise,
)

pytestmark = pytest.mark.unit


def test_hill_alpha_recovers_a_known_power_law():
    rng = np.random.default_rng(0)
    alpha = 3.0
    # Density ~ lambda^-alpha on [1, inf): survival exponent alpha - 1, inverse-CDF sampling.
    lam = rng.uniform(size=50_000) ** (-1.0 / (alpha - 1.0))
    assert hill_alpha(lam) == pytest.approx(alpha, rel=0.05)


def test_hill_alpha_needs_a_tail():
    assert np.isnan(hill_alpha(np.ones(3)))


def test_stable_rank_of_identity_and_rank_one():
    assert summarise(np.eye(16))[0] == pytest.approx(16.0)
    u = np.arange(1.0, 17.0)[:, None]
    assert summarise(u @ u.T)[0] == pytest.approx(1.0)


def _checkpoint(path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    g = torch.Generator().manual_seed(0)
    tensors = {
        "0:models.generator.conv.weight": torch.randn(16, 8, 3, 3, generator=g),
        "1:models.generator.conv.bias": torch.randn(16, generator=g),
        "2:models.generator.tiny.weight": torch.randn(4, 4, generator=g),
        "3:models.generator.head.weight": torch.randn(32, 16, generator=g),
        "4:optim.generator.state[0].step": torch.tensor(1.0),
    }
    save_file(tensors, str(path))
    return path


def test_layer_spectra_reads_matrices_and_names_the_skipped(tmp_path):
    spectra, skipped = layer_spectra(_checkpoint(tmp_path / "best.safetensors"))
    by_name = {s.name: s for s in spectra}
    assert set(by_name) == {"generator.conv.weight", "generator.head.weight"}
    assert by_name["generator.conv.weight"].shape == (16, 8, 3, 3)  # read as 16 x 72
    assert 1.0 <= by_name["generator.head.weight"].stable_rank <= 16.0
    assert skipped == ["generator.tiny.weight"]  # 4 < MIN_DIM
    assert MIN_DIM > 4


def test_the_figure_draws_from_a_run(tmp_path):
    from spectramr.infrastructure.reporting.plotters.weights import FIGURES

    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    _checkpoint(run / "checkpoints" / "best.safetensors")
    out = FIGURES["fig_4_5_weight_spectra"](
        None, tmp_path / "fig", weight_runs={"arm": run}, formats=("png",), dpi=60
    )
    assert out is not None and (tmp_path / "fig.png").exists()


def test_a_complex_layer_is_one_complex_matrix(tmp_path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    g = torch.Generator().manual_seed(1)
    re, im = torch.randn(16, 8, 3, 3, generator=g), torch.randn(16, 8, 3, 3, generator=g)
    save_file(
        {"0:models.g.conv.weight_real": re, "1:models.g.conv.weight_imag": im},
        str(tmp_path / "c.safetensors"),
    )
    [layer], _ = layer_spectra(tmp_path / "c.safetensors")
    assert layer.name == "g.conv.weight"
    w = (re + 1j * im).reshape(16, -1).numpy()
    assert layer.sigma_max == pytest.approx(np.linalg.svd(w, compute_uv=False)[0], rel=1e-6)
