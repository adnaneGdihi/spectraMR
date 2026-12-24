"""The tto objective registry and the Bloch-signal objective."""

from __future__ import annotations

import subprocess
import sys
import typing

import pytest
import torch

from spectramr.config.schemas.validation import TestTimeOptimizationConfigSchema
from spectramr.infrastructure.optimization.tto import objectives as obj
from spectramr.infrastructure.training.strategies.mixins.validation_measurement import (
    measurement_operands,
)

from ._tto_synthetic import H, W, scene


def test_the_schema_literal_is_the_registry() -> None:
    args = typing.get_args(TestTimeOptimizationConfigSchema.model_fields["objective"].annotation)
    assert set(args) == set(obj.list_tto_objectives())


def test_planted_a_third_objective_turns_the_literal_check_red(monkeypatch) -> None:
    monkeypatch.setattr(obj, "TTO_OBJECTIVES", dict(obj.TTO_OBJECTIVES))

    @obj.register_tto_objective("planted")
    class _Planted:
        pass

    args = typing.get_args(TestTimeOptimizationConfigSchema.model_fields["objective"].annotation)
    assert set(args) != set(obj.list_tto_objectives())


def test_a_swapped_weights_table_isolates_a_planted_registration(monkeypatch) -> None:
    monkeypatch.setattr(obj, "WEIGHT_OBJECTIVES", dict(obj.WEIGHT_OBJECTIVES))
    obj.register_tto_objective("planted_w", kind="weights")(type("W", (), {}))
    assert "planted_w" in obj.list_tto_objectives("weights")
    monkeypatch.undo()
    assert "planted_w" not in obj.list_tto_objectives("weights")


def test_a_duplicate_name_raises() -> None:
    with pytest.raises(ValueError, match="already registered"):
        obj.register_tto_objective("bloch_signal")(type("Dup", (), {}))


def test_reachable_from_a_cold_import_of_the_validation_mixin() -> None:
    code = (
        "import spectramr.infrastructure.training.strategies.mixins.model_validation;"
        "from spectramr.infrastructure.optimization.tto.objectives import TTO_OBJECTIVES;"
        "print('bloch_signal' in TTO_OBJECTIVES)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_the_bloch_objective_is_lower_at_the_true_maps_than_at_the_perturbed_ones() -> None:
    generator, batch, truth, _ = scene()
    out = generator(torch.zeros(2, 1, H, W))
    operands = measurement_operands(batch, out)
    objective = obj.BlochSignalObjective(generator.bloch)
    objective.bind(operands, generator.last_acquisition_params, torch.ones(2, dtype=torch.bool))
    at_truth = objective.data_term(truth)
    at_network = objective.data_term(generator.last_tissue_params)
    assert at_truth < 0.1 * at_network


def test_an_inactive_slice_contributes_nothing() -> None:
    generator, batch, _, _ = scene()
    out = generator(torch.zeros(2, 1, H, W))
    objective = obj.BlochSignalObjective(generator.bloch)
    objective.bind(
        measurement_operands(batch, out),
        generator.last_acquisition_params,
        torch.zeros(2, dtype=torch.bool),
    )
    assert objective.data_term(generator.last_tissue_params) == 0
