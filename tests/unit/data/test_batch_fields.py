"""``batch_tensor``: moved verbatim from ``mixins/validation_context`` into the data layer.

The rows pinning ``read_batch_field`` are why ``require_measurement`` does not read through it:
on these four shapes the two readers answer differently, and the strategies' readers run
``batch_tensor``.
"""

import pytest
import torch

from spectramr.data.batch_fields import batch_tensor
from spectramr.data.batch_types import BatchAdapter, TrainingBatch, read_batch_field


def _dict() -> dict:
    return {"measured_kspace": torch.ones(1, 2, 4, 4), "mask": torch.ones(1, 1, 4, 4)}


def test_the_strategy_mixin_reexports_the_same_function():
    from spectramr.infrastructure.training.strategies.mixins import validation_context

    assert validation_context.batch_tensor is batch_tensor


def test_a_dict_field_is_returned_as_is():
    batch = _dict()
    assert batch_tensor(batch, "mask") is batch["mask"]
    assert batch_tensor(batch, "absent") is None
    assert batch_tensor(None, "mask") is None


def test_a_training_batch_reads_metadata_then_the_bound_mask_and_maps():
    maps = torch.ones(1, 2, 4, 4)
    batch = BatchAdapter.from_dict(
        {**_dict(), "coil_maps": maps, "input": torch.zeros(1), "target": torch.zeros(1)}
    )
    assert batch_tensor(batch, "measured_kspace") is batch.metadata["measured_kspace"]
    assert batch_tensor(batch, "mask") is batch.mask
    assert batch_tensor(batch, "sensitivity") is maps


def test_a_torchio_image_dict_is_unwrapped_and_read_batch_field_does_not():
    y = torch.ones(1, 2, 4, 4)
    batch = {"measured_kspace": {"data": y}}
    assert batch_tensor(batch, "measured_kspace") is y
    assert isinstance(read_batch_field(batch, "measured_kspace"), dict)


def test_a_non_tensor_is_absent_and_read_batch_field_returns_it():
    batch = {"mask": [1, 0]}
    assert batch_tensor(batch, "mask") is None
    assert read_batch_field(batch, "mask") == [1, 0]


def test_conflicting_coil_aliases_do_not_reach_another_key():
    batch = {**_dict(), "sensitivity": torch.rand(1, 2, 4, 4), "coil_maps": torch.rand(1, 2, 4, 4)}
    assert batch_tensor(batch, "measured_kspace") is batch["measured_kspace"]
    with pytest.raises(ValueError, match="conflicting coil sensitivity maps"):
        read_batch_field(batch, "measured_kspace")


def test_metadata_mask_wins_over_the_bound_mask_and_read_batch_field_takes_the_bound_one():
    meta_mask, bound_mask = torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4)
    batch = TrainingBatch(
        input=torch.zeros(1), target=torch.zeros(1), mask=bound_mask, metadata={"mask": meta_mask}
    )
    assert batch_tensor(batch, "mask") is meta_mask
    assert read_batch_field(batch, "mask") is bound_mask


def test_the_pair_marker_is_the_crates() -> None:
    import spectramr_io

    from spectramr.data.batch_fields import PAIR_MARKER

    assert PAIR_MARKER == spectramr_io.PAIR_MARKER == "held_complex_pairs"
