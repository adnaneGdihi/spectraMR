"""The validation-input determinism diagnostic's walk and verdict (no loader is built)."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.unit

_SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts/diagnostics/validation_input_determinism.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("_val_input_determinism", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_tensor_of_a_nested_batch_is_walked() -> None:
    @dataclasses.dataclass
    class Batch:
        input: torch.Tensor
        metadata: dict

    batch = Batch(
        torch.zeros(1), {"kspace_scale": torch.ones(2), "ids": ["a"], "maps": [torch.ones(3)]}
    )
    keys = [k for k, _ in _load()._tensors({"b": batch, "n": 3})]
    assert keys == ["b.input", "b.metadata.kspace_scale", "b.metadata.maps[0]"]


def test_a_tensor_that_moves_between_trials_is_named() -> None:
    differing = _load().differing
    same = {"t1": {"batch00.input": "a"}, "t2": {"batch00.input": "a"}}
    assert differing(same) == []
    moved = {
        "t1": {"batch00.input": "a", "batch00.target": "x"},
        "t2": {"batch00.input": "b", "batch00.target": "x"},
    }
    assert differing(moved) == ["batch00.input"]
