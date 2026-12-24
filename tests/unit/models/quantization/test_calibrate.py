"""SPEC-LIFECYCLE-001 Q1: range collection and the normalized-representation refusals."""

from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from torch import nn

from spectramr.models.quantization import calibrate as c
from spectramr.models.quantization.types import (
    HIST_BINS,
    LayerQuantRule,
    NormalizationContractError,
    RangeRow,
    RangeTable,
)

ARM = (
    Path(__file__).resolve().parents[4]
    / "experiments/inprogress/efficiency/experiment_96_model_pruning_&_quantization.yaml"
)


def _row(amax: float = 1.0) -> RangeRow:
    return RangeRow(
        amax=amax, scale=amax / 127, percentile=100.0, clipped_fraction=0.0,
        histogram=(0,) * HIST_BINS, bin_edges=(0.0, amax),
    )  # fmt: skip


def _table(**rows: RangeRow) -> RangeTable:
    return RangeTable(calibrator="max", batches_used=1, rows=rows)


def test_collect_ranges_consumes_exactly_n_batches_and_fills_each_ruled_layer() -> None:
    model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.Conv2d(2, 1, 3))
    loader = [torch.randn(2, 1, 8, 8) for _ in range(5)]
    table = c.collect_ranges(model, loader, {"0": LayerQuantRule(0), "1": LayerQuantRule(0)}, 3)
    assert table.batches_used == 3 and set(table.rows) == {"0", "1"}
    assert len(table.rows["0"].histogram) == 2048


def test_refuses_when_the_manifest_lacks_the_normalization_record() -> None:
    with pytest.raises(NormalizationContractError, match="normalized representation"):
        c.require_normalized_input(None, input_domain="kspace")


def test_refuses_an_identity_normalization_record() -> None:
    with pytest.raises(NormalizationContractError, match="normalized representation"):
        c.require_normalized_input({"enabled": False, "scale_domain": "kspace"}, input_domain="kspace")


# Flipped: the user decided experiment_96 as written is refused, with the real exception.
def test_refuses_experiment_96_as_written() -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec

    cfg = TrainingSettings.from_yaml(str(ARM))
    record = asdict(KSpaceNormalizationSpec.from_data_config(cfg.data))
    assert record["enabled"] is False  # image-domain input, both normalizations off
    with pytest.raises(NormalizationContractError):
        c.require_normalized_input(record, input_domain="image")


def test_a_first_layer_amax_above_the_declared_bound_fails_raw_kspace() -> None:
    failures = c.check_quant_ranges_recorded(
        _table(**{"0": _row(amax=5e4)}),
        quantized_layers=["0"], physics_layers=[], first_layer="0", amax_bound=10.0,
    )  # fmt: skip
    assert len(failures) == 1 and "amax" in failures[0]


def test_a_quantized_layer_missing_from_the_table_fails() -> None:
    failures = c.check_quant_ranges_recorded(
        _table(**{"0": _row()}),
        quantized_layers=["0", "1"], physics_layers=[], first_layer="0", amax_bound=10.0,
    )  # fmt: skip
    assert len(failures) == 1 and "'1'" in failures[0]


def test_a_row_for_a_physics_module_fails() -> None:
    failures = c.check_quant_ranges_recorded(
        _table(**{"0": _row(), "dc.conv": _row()}),
        quantized_layers=["0"], physics_layers=["dc.conv"], first_layer="0", amax_bound=10.0,
    )  # fmt: skip
    assert len(failures) == 1 and "dc.conv" in failures[0]


def test_collect_ranges_matches_the_true_amax_and_histogram_mass() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.Conv2d(2, 1, 3, padding=1))
    xs = [torch.randn(2, 1, 8, 8) for _ in range(4)]
    table = c.collect_ranges(model, xs, {"0": LayerQuantRule(0), "1": LayerQuantRule(0)}, 3)
    assert table.rows["0"].amax == pytest.approx(max(x.abs().max().item() for x in xs[:3]))
    assert sum(table.rows["0"].histogram) == 3 * 2 * 8 * 8
    assert table.rows["0"].scale == pytest.approx(table.rows["0"].amax / 127)


def test_percentile_calibrator_clips_and_unknown_calibrator_raises() -> None:
    x = torch.randn(4, 1, 16, 16)
    x[0, 0, 0, 0] = 1e3  # one outlier in 1024 values
    model = nn.Sequential(nn.Conv2d(1, 1, 1))
    mx = c.collect_ranges(model, [x], {"0": LayerQuantRule(0)}, 1)
    pc = c.collect_ranges(model, [x], {"0": LayerQuantRule(0)}, 1, calibrator="percentile", percentile=99.0)
    assert pc.rows["0"].scale < mx.rows["0"].scale / 10 and pc.rows["0"].clipped_fraction > 0
    with pytest.raises(ValueError, match="calibrator"):
        c.collect_ranges(model, [x], {"0": LayerQuantRule(0)}, 1, calibrator="median")  # type: ignore[arg-type]


def test_a_normalized_kspace_record_passes_and_a_short_loader_raises() -> None:
    c.require_normalized_input({"enabled": True}, input_domain="kspace")
    with pytest.raises(NormalizationContractError):
        c.require_normalized_input(None, input_domain="image")
    with pytest.raises(ValueError, match="requested"):
        c.collect_ranges(nn.Conv2d(1, 1, 1), [torch.zeros(1, 1, 2, 2)], {"": LayerQuantRule(0)}, 2)
