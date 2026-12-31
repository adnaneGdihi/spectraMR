"""The hand-over of a validation batch to the condition probe."""

from types import SimpleNamespace
from typing import Any

import torch

from spectramr.infrastructure.training.strategies.mixins.validation import ValidationMixin


def test_an_attached_probe_gets_the_batch_and_an_absent_one_nothing():
    strategy: Any = ValidationMixin()
    seen: dict[str, Any] = {}
    rows = [torch.full((1,), float(i)) for i in range(3)]
    strategy._observe_condition(*rows, {"condition_index": 0}, 4)
    strategy._condition_probe = SimpleNamespace(observe=lambda **row: seen.update(row))
    strategy._observe_condition(*rows, {"condition_index": 0}, 4)
    assert [seen[k] for k in ("prediction", "input_batch", "target")] == rows
    assert seen["batch_data"] == {"condition_index": 0}
    assert seen["batch_index"] == 4 and seen["maps"] is None
