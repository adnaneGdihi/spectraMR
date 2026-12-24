"""SPEC-LIFECYCLE-001 Q1/Q2/Q4: declarations are green; the package is reachable from a cold import."""

import dataclasses
import subprocess
import sys

import pytest
from pydantic import ValidationError

from spectramr.models.quantization import types as t


def _row(**over):
    base = {
        "amax": 1.0, "scale": 0.01, "percentile": 99.99, "clipped_fraction": 0.0,
        "histogram": (0,) * t.HIST_BINS, "bin_edges": (0.0, 1.0),
    }  # fmt: skip
    return t.RangeRow(**(base | over))


def test_layer_quant_rule_is_frozen_with_per_tensor_activations() -> None:
    rule = t.LayerQuantRule(weight_axis=0)
    assert rule.act == "per_tensor"
    with pytest.raises(dataclasses.FrozenInstanceError):
        rule.weight_axis = 1  # type: ignore[misc]


def test_quant_spec_is_frozen_and_forbids_extras_and_unknown_values() -> None:
    spec = t.QuantSpec(method="int8_static", layers={"0": t.LayerQuantRule(0)}, unquantized={})
    assert spec.pinned_dtype == "fp32"
    with pytest.raises(ValidationError):
        spec.method = "int8_weight"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        t.QuantSpec(method="int4_weight", layers={}, unquantized={})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        t.QuantSpec(method="int8_static", layers={}, unquantized={}, extra=1)  # type: ignore[call-arg]


def test_pinned_policy_defaults_to_fp32_and_rejects_unknown_dtype() -> None:
    assert t.PinnedPolicy().dtype == "fp32"
    with pytest.raises(ValidationError):
        t.PinnedPolicy(dtype="bf16")  # type: ignore[arg-type]


def test_range_row_histogram_has_exactly_2048_bins() -> None:
    assert len(_row().histogram) == 2048
    with pytest.raises(ValidationError):
        _row(histogram=(0,) * 10)
    with pytest.raises(ValidationError):
        _row(clipped_fraction=1.5)


def test_range_table_round_trips_through_quant_ranges_json() -> None:
    table = t.RangeTable(calibrator="percentile", batches_used=3, rows={"body.0": _row()})
    assert t.RangeTable.model_validate_json(table.model_dump_json()) == table
    with pytest.raises(ValidationError):
        t.RangeTable(calibrator="median", batches_used=3, rows={})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        t.RangeTable(calibrator="max", batches_used=0, rows={})


def test_the_package_is_reachable_from_a_cold_import_and_registers_the_builtin_rules() -> None:
    # Was: "not reachable" while a prototype; it moved into the model-registry walk in this PR.
    code = (
        "from spectramr.models.init_registry import populate_model_registry;"
        "populate_model_registry();"
        "from spectramr.models.quantization.rules import QUANT_RULES;"
        "print(sorted(t.__name__ for t in QUANT_RULES))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    got = out.stdout.strip().splitlines()[-1]
    assert "Conv2d" in got and "ConvTranspose2d" in got and "Linear" in got
