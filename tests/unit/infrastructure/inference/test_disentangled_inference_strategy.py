"""``DisentangledInferenceStrategy.postprocess_output``: the tanh remap is decided per sample."""

from __future__ import annotations

import torch

from spectramr.infrastructure.inference.disentangled_inference_strategy import (
    DisentangledInferenceStrategy,
)


def _strategy():
    strategy = object.__new__(DisentangledInferenceStrategy)
    strategy.disentangled_config = {}
    return strategy


def _rows():
    # Row 0 and 2 are wholly non-negative, rows 1 and 3 reach below zero.
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(4, 1, 5, 5, generator=gen)
    return x + torch.tensor([0.0, -0.5, 0.2, -1.0]).view(-1, 1, 1, 1)


def test_a_batch_equals_its_rows_one_at_a_time():
    strategy, x = _strategy(), _rows()
    batched, _ = strategy.postprocess_output(x)
    single = torch.cat([strategy.postprocess_output(x[i : i + 1])[0] for i in range(len(x))])
    assert torch.equal(batched, single)


def test_each_row_equals_the_one_slice_formula():
    strategy, x = _strategy(), _rows()
    batched, _ = strategy.postprocess_output(x)
    for i in range(len(x)):
        row = x[i : i + 1]
        if row.min() < 0:
            row = (row + 1.0) / 2.0
        assert torch.equal(batched[i : i + 1], torch.clamp(row, 0.0, 1.0))
