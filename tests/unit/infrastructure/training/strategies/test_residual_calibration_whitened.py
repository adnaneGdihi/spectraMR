"""Stage A end to end on a whitened arm: calibrate, load, draw, and the A3 guarantee.

The batches are the model (whitened) basis; the scoring frame is ``U`` times them at the loader
scale, with ``U`` non-unitary and ``tr(U U^H) != C``. The calibration fits there, the seam
loads the artifact and draws in the model basis, and the energy the draw lands in each
delivered cell, mapped to the scoring frame, must equal that cell's cross (A3: the delivered
kappa makes the draw-time spread equal cross on the calibration split).
"""

from __future__ import annotations

import json

import pytest
import torch

from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.infrastructure.calibration.residual_calibration import CALIBRATED_CONTRASTS
from spectramr.infrastructure.physics.coil_basis import whiten_coils
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import (
    ResidualEnsembleSeam,
)
from spectramr.models.diffusion.null_space_residual import (
    cell_label,
    open_cells,
    ring_gap_cells,
)
from spectramr.models.diffusion.residual_scales import kappa_key

from . import _residual_fixtures as fx
from ._diffusion_source import patch_noise_sigma_source
from .test_residual_calibration_pass import BATCHES, SUBJECTS, _calibrate
from .test_residual_ensemble_validation import SCALE

#: Sigma^{1/2} of the raw coils: non-unitary, tr(U U^H) = 4.74 on two coils.
UNWHITEN = torch.tensor([[2.0, 0.5j], [0.0, 0.7]], dtype=torch.complex64)
#: Monte Carlo of the draw: 64 members put its error well under the jackknife SE (4 do not).
MEMBERS = 64


@pytest.fixture(autouse=True)
def _whitened_source(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_noise_sigma_source(monkeypatch, lambda config: "whitened")


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory: pytest.TempPathFactory):
    mp = pytest.MonkeyPatch()
    patch_noise_sigma_source(mp, lambda config: "whitened")
    try:
        unwhitener = UNWHITEN.expand(fx.BATCH, -1, -1).contiguous()
        host, path = _calibrate(tmp_path_factory.mktemp("w"), unwhitener=unwhitener)
    finally:
        mp.undo()
    return host, json.loads(path.read_text())


def _drawn_energy(host) -> dict[str, float]:
    """Energy of the delivered draw per cell key, in the scoring frame, over the split."""
    key = host._calibration_pass.key
    seam = ResidualEnsembleSeam(fx.config(), host.residual_checkpoint, key)
    labels = {c: cell_label(c, key.gap_edges) for c in open_cells(key.gap_edges)}
    energy: dict[str, float] = {}
    for s in range(SUBJECTS):
        for b in range(BATCHES):
            data = fx.batch(seed=100 * s + b)
            rung = fx.draw(seam, data, n=MEMBERS)
            mu = fx.interleaved(data["mu"])
            residual = torch.stack([_as_complex_image(m - mu) for m in rung.members])
            raw = whiten_coils(residual, UNWHITEN) * SCALE
            power = raw.abs().square().sum(dim=2).mean(dim=0)  # [B, H, W]
            cells = ring_gap_cells(data["mask"], -1, key.gap_edges)
            on = rung.free[:, 0]
            for row, contrast in enumerate(fx.CONTRASTS):
                for cell, label in labels.items():
                    k = kappa_key(label, contrast, fx.ACCEL)
                    hit = on[row] & (cells[row] == cell)
                    energy[k] = energy.get(k, 0.0) + float(power[row][hit].sum())
    return energy


def test_the_draw_spends_each_delivered_cells_cross_in_the_scoring_frame(calibrated) -> None:
    """PLANTED: U without the basis map, or without denom_scale, misses cross by tr or 9x."""
    host, artifact = calibrated
    delivered = {k: v for k, v in artifact["kappa"].items() if v > 0}
    assert delivered, artifact["closed_reason"]
    cross = {
        k: sum(float(g[f"{k}|cross"]) for g in host._calibration_pass.total.values())
        for k in delivered
    }
    drawn = _drawn_energy(host)
    table = {
        k: (
            round(drawn[k] / cross[k], 4),
            round(artifact["kappa_se"][k] / artifact["kappa"][k], 4),
        )
        for k in delivered
    }
    print("\ncell: drawn/cross, SE/kappa", table)
    for k, (ratio, rel_se) in table.items():
        assert abs(ratio - 1) <= rel_se, (k, table)


def test_the_sigma_check_reads_one_in_the_raw_frame(calibrated) -> None:
    """PLANTED: the noise read as C sigma^2 reports tr(U U^H) / C = 2.37 on a whitened arm."""
    _, artifact = calibrated
    checks = artifact["sigma_check"]
    assert checks and {k.split("/")[1] for k in checks} <= CALIBRATED_CONTRASTS
    assert all(abs(v - 1) < 0.1 for v in checks.values()), checks
