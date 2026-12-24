"""A calibration batch is read the same whether it is a dict or a ``TrainingBatch``."""

from __future__ import annotations

import torch
from torch import nn

from spectramr.data.batch_types import TrainingBatch
from spectramr.infrastructure.calibration.cohort import (
    batch_size,
    batch_to_device,
    calibration_input_target,
    select_images,
    unpack_calibration_pair,
)


class _FieldEcho(nn.Module):
    """Returns its input scaled by the field strength it was handed."""

    def forward(self, x: torch.Tensor, field_strength: torch.Tensor) -> torch.Tensor:
        return x * field_strength.view(-1, 1, 1, 1)


def _training_batch() -> TrainingBatch:
    return TrainingBatch(
        input=torch.ones(2, 1, 4, 4),
        target=torch.zeros(2, 1, 4, 4),
        metadata={"field_strength": torch.tensor([3.0, 7.0]), "subject_id": ["a", "b"]},
    )


def test_a_training_batch_forwards_its_field_strength():
    """Regression: a TrainingBatch was refused as carrying no input/target pair, and the
    field-strength read beside it answered None for any non-dict batch."""
    pred, target = unpack_calibration_pair(_training_batch(), _FieldEcho())
    assert torch.equal(pred[:, 0, 0, 0], torch.tensor([3.0, 7.0]))
    assert torch.equal(target, torch.zeros(2, 1, 4, 4))


def test_dict_and_training_batch_agree():
    tb = _training_batch()
    as_dict = {"input": tb.input, "target": tb.target, **tb.metadata}
    for batch in (tb, as_dict):
        x, y = calibration_input_target(batch)
        assert x is tb.input and y is tb.target
        assert batch_size(batch) == 2
        kept = select_images(batch, [1])
        assert kept["input"].shape[0] == 1 and kept["subject_id"] == ["b"]
        assert torch.equal(kept["field_strength"], torch.tensor([7.0]))
        moved = batch_to_device(batch, "cpu")
        assert torch.equal(moved["field_strength"], tb.metadata["field_strength"])


def test_a_tuple_batch_still_reads_positionally():
    x, y = torch.ones(2, 1, 4, 4), torch.zeros(2, 1, 4, 4)
    assert calibration_input_target((x, y)) == (x, y)
    assert select_images((x, y), [0])[0].shape[0] == 1
