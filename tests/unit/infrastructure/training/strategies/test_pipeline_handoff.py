"""The hand-off of a chain of stages."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.strategies.pipeline_handoff import hand_off


def test_each_stage_reads_what_the_one_before_passed_on() -> None:
    seen = []

    def forward(name: str, x: torch.Tensor) -> torch.Tensor:
        seen.append((name, float(x)))
        return x + 1

    last, outputs = hand_off(torch.tensor(0.0), ["a", "b", "c"], forward)
    assert float(last) == 3 and seen == [("a", 0.0), ("b", 1.0), ("c", 2.0)]
    assert {k: float(v) for k, v in outputs.items()} == {"a": 1.0, "b": 2.0, "c": 3.0}
    doubled, outputs = hand_off(torch.tensor(0.0), ["a", "b"], forward, lambda name, y: 2 * y)
    assert float(outputs["b"]) == 3.0 and float(doubled) == 6.0
