"""The simulator replay gives a session's noise-free k-space back from its true maps."""

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.data.plane.datasets._scanner_twin_replay import replay_anatomy, simulate_replay
from spectramr.infrastructure.physics.fft_ops import ifft2c
from tests.unit.data.plane.datasets.test_scanner_twin_tissue import _scanner


def test_true_maps_give_the_sessions_magnitudes_back():
    s = _scanner(
        {"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}}, item="session"
    )
    item = s.build(
        "session", patient_class="brain/tumour", preset="nominal", patient_seed=7, item_seed=8,
        coil_seed=9,
    )  # fmt: skip
    maps = {k: item[k] for k in ("t1_ms", "t2_ms", "pd", "adc")}
    out = simulate_replay(
        s.config, maps, item["sensitivity_complex"], item["contrast_mask"],
        item["acquisition_vector"], [0, 1],
    )  # fmt: skip
    assert out.shape == (2, *item["sensitivity_complex"].shape) and out.is_complex()
    truth = item["reference_contrasts"]
    coils = item["sensitivity_complex"]
    inner = -torch.nn.functional.max_pool2d(-(item["pd"] > 0).float(), 5, 1, 2)

    def error(k):
        again = (coils.conj() * ifft2c(k)).sum(1).abs()
        return float(((again - truth).abs() * inner).sum() / (truth * inner).sum())

    wrong = simulate_replay(
        s.config, {**maps, "t2_ms": maps["t2_ms"] / 2}, coils, item["contrast_mask"],
        item["acquisition_vector"], [0, 1],
    )  # fmt: skip
    # Away from the edge of the head; the maps are voxel averages and B1 is not replayed.
    assert error(out) < 0.15 < error(wrong)
    # A line lies where the mask has it, and only there.
    kept = item["contrast_mask"].bool()[:, None].expand(out.shape)
    assert not out[~kept].any() and out.abs().amax((1, 3)).bool().equal(kept[:, 0].any(-1))


def test_a_protocol_the_simulator_does_not_replay_is_refused():
    s = _scanner(
        {
            "t1w": {"tr_ms": 500, "te_ms": 15, "contrast_minutes": 2},
            "pdw": {"tr_ms": 4000, "te_ms": 15},
        },
        item="session",
    )
    with pytest.raises(ValueError, match="'t1w' is not one"):
        replay_anatomy(s.config, [0])
