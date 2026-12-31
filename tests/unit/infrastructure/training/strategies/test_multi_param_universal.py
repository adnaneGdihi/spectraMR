"""The universal network's further terms: wiring both ways, requests from the table, masked terms."""

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.training.multi_param_universal import UniversalMappingSchema
from spectramr.infrastructure.training.strategies.multi_param_terms import table_field
from spectramr.infrastructure.training.strategies.multi_param_universal import (
    check_universal,
    contrast_loss,
    read_request,
    term_keys,
    universal_losses,
)


def _cfg(**blocks):
    return SimpleNamespace(likelihood="none", universal=UniversalMappingSchema(**blocks))


def test_an_output_and_its_term_go_together():
    network = SimpleNamespace(synthesis=object(), errors=None, healthy=None, sharpening=None)
    check_universal(network, _cfg(synthesis={}))
    for cfg in (_cfg(), _cfg(synthesis={}, healthy={})):
        with pytest.raises(ValueError, match="set together"):
            check_universal(network, cfg)


def test_the_request_is_the_tables_rows_and_refuses_what_has_no_formula():
    batch = {
        "observed_contrasts": torch.zeros(2, 2, 4, 4),
        "acquisition_params": [
            {"TR_ms": torch.tensor([500.0, 600.0]), "TE_ms": 15.0, "b_s_per_mm2": 0.0},
            {"TR_ms": 4000.0, "TE_ms": 90.0, "b_s_per_mm2": 0.0, "minutes": 2.0},
        ],
    }
    kinds, params, picked = read_request(batch, [0], torch.device("cpu"))
    assert kinds == ("spin_echo",) and picked == [0]
    assert params[:, 0].tolist() == [[500.0, 15.0, 0.0, 0.0], [600.0, 15.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="no signal formula"):
        read_request(batch, None, torch.device("cpu"))


def test_the_healthy_term_reads_only_lesion_free_items():
    pred = {
        "contrasts": torch.stack([torch.ones(1, 4, 4), 5 * torch.ones(1, 4, 4)]),
        "healthy_mean": torch.zeros(2, 1, 4, 4),
        "healthy_log_var": torch.zeros(2, 1, 4, 4),
    }
    lesion = torch.zeros(2, 1, 4, 4)
    lesion[1, 0, 0, 0] = 1
    out = universal_losses(_cfg(healthy={"weight": 2.0}), pred, {"lesion_mask": lesion})
    assert float(out["loss_healthy"]) == pytest.approx(2.0)


def test_a_term_without_its_truth_is_refused():
    pred = {"b1": torch.ones(1, 1, 4, 4), "b1_log_var": torch.zeros(1, 1, 4, 4)}
    with pytest.raises(ValueError, match="error_b1"):
        universal_losses(_cfg(errors={}), pred, {})


def test_a_diffusion_contrast_needs_an_adc_and_the_simulator_a_session():
    batch = {
        "observed_contrasts": torch.zeros(1, 1, 4, 4),
        "acquisition_params": [{"TR_ms": 1.0, "TE_ms": 1.0, "b_s_per_mm2": 1000.0}],
    }
    with pytest.raises(ValueError, match="adc_scale"):
        read_request(batch, None, torch.device("cpu"), adc=False)
    network = SimpleNamespace(synthesis=None, errors=None, healthy=None, sharpening=None)
    with pytest.raises(ValueError, match=r"needs data\.scanner_twin"):
        check_universal(network, _cfg(replay={"verify": "simulator"}), SimpleNamespace())


def test_the_sharpening_term_skips_withheld_contrasts():
    pred = {
        "contrasts": torch.cat([torch.ones(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)], dim=1),
        "sharp": torch.zeros(1, 2, 4, 4),
        "sharp_log_var": torch.zeros(1, 2, 4, 4),
    }
    batch = {
        "reference_contrasts": torch.cat([torch.ones(1, 1, 4, 4), 9 * torch.ones(1, 1, 4, 4)], 1)
    }
    out = universal_losses(_cfg(sharpening={}), pred, batch)
    assert float(out["loss_sharpening"]) == pytest.approx(1.0)


def test_an_item_without_truth_is_left_out_of_the_mean_not_counted_as_zero():
    pred = {"b1": torch.ones(2, 1, 4, 4), "b1_log_var": torch.zeros(2, 1, 4, 4)}
    truth = torch.cat([torch.full((1, 1, 4, 4), 1.2), torch.full((1, 1, 4, 4), 9.0)])
    batch = {"error_b1": truth, "has_error_b1": torch.tensor([True, False])}
    out = universal_losses(_cfg(errors={}), pred, batch)
    assert float(out["loss_errors"]) == pytest.approx(2.0, rel=1e-5)
    cfg = SimpleNamespace(
        likelihood="none", partial_truth=True, universal=_cfg(errors={}).universal
    )
    assert float(universal_losses(cfg, pred, {})["loss_errors"]) == 0.0


def test_a_table_column_lands_on_the_asked_device_with_its_default():
    device = torch.device("meta")
    table = [{"TR_ms": torch.tensor([1.0, 2.0])}, {}]
    assert table_field(table, 0, "TR_ms", 2, device).device == device
    assert table_field(table, 1, "nex", 2, torch.device("cpu"), 1.0).tolist() == [1.0, 1.0]


def test_every_switched_on_term_has_a_column_named_as_its_loss():
    cfg = _cfg(errors={}, replay={})
    cfg.parameters, cfg.contrast_weight, cfg.bloch_consistency_lambda = ["t1", "pd"], 2.0, 0.0
    assert term_keys(cfg) == {
        "loss_t1", "loss_pd", "loss_contrasts", "loss_errors", "loss_replay",
    }  # fmt: skip



def test_reconstructions_without_a_reference_are_skipped_only_under_partial_truth():
    pred = {"contrasts": torch.ones(2, 1, 4, 4, requires_grad=True)}
    cfg = _cfg()
    with pytest.raises(ValueError, match="reference_contrasts"):
        contrast_loss(cfg, pred, {})
    cfg.partial_truth = True
    assert contrast_loss(cfg, pred, {}).detach() == 0.0
