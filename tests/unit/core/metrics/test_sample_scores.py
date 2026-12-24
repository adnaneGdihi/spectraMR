"""``sample_scores``: which inputs a batch is cut along, and what a per-slice value is."""

from __future__ import annotations

import pickle

import pytest
import torch

from spectramr.core.metrics import batch_memo
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.sample_scores import (
    KnownSampleMean,
    PerSampleValue,
    per_sample_scores,
    sample_inputs,
    scoring_per_sample,
)

pytestmark = pytest.mark.unit

_B = 4


def _pair():
    return torch.rand(_B, 1, 8, 8), torch.rand(_B, 1, 8, 8)


def _cut(**kwargs):
    p, t = _pair()
    return p, t, sample_inputs(p, t, (p, t), None, kwargs)


def test_the_scope_is_off_by_default_and_closes() -> None:
    assert not scoring_per_sample()
    with per_sample_scores():
        assert scoring_per_sample()
    assert not scoring_per_sample()


def test_a_per_sample_value_is_its_batch_float_and_arithmetic_drops_the_slices() -> None:
    v = PerSampleValue(2.5, torch.tensor([1.0, 4.0]))
    assert v == 2.5 and torch.equal(v.samples, torch.tensor([1.0, 4.0]))
    assert type(v - 1.0) is float
    assert type(pickle.loads(pickle.dumps(v))) is float


def test_prediction_target_and_per_sample_context_fields_are_cut_per_slice() -> None:
    maps = torch.rand(_B, 4, 8, 8)
    shared_mask = torch.ones(1, 1, 8, 8)
    ctx = MetricContext(coil_maps=maps, mask=shared_mask, signal_domain="kspace", acceleration=4.0)
    p, t, inputs = _cut(context=ctx, data_range=1.0)
    assert len(inputs) == _B
    for b, one in enumerate(inputs):
        assert torch.equal(one.predictions, p[b : b + 1]) and torch.equal(one.targets, t[b : b + 1])
        assert torch.equal(one.kwargs["context"].coil_maps, maps[b : b + 1])
        # Leading axis 1: one operand for all, on the batch's own storage.
        assert one.kwargs["context"].mask is inputs[0].kwargs["context"].mask
        assert one.kwargs["context"].mask.data_ptr() == shared_mask.data_ptr()
        assert one.kwargs["context"].signal_domain == "kspace"
        assert one.kwargs["data_range"] == 1.0


def test_a_per_slice_data_range_is_cut_too() -> None:
    p, t = _pair()
    inputs = sample_inputs(p, t, (p, t), torch.arange(_B, dtype=torch.float32), {})
    assert [float(one.slice_range) for one in inputs] == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    "field",
    [
        # [C, C] with C == B: a leading-axis guess would hand each slice one row of it.
        {"noise_cov": torch.eye(_B)},
        {"reconstructor": lambda x: x},
        {"members": torch.rand(2, _B, 1, 8, 8)},
    ],
)
def test_a_context_field_without_a_per_slice_definition_raises(field) -> None:
    with pytest.raises(ValueError, match="batch_size: 1"):
        _cut(context=MetricContext(**field))


def test_a_tensor_keyword_without_a_per_slice_definition_raises() -> None:
    with pytest.raises(ValueError, match="'weights'"):
        _cut(weights=torch.ones(_B))


def test_a_per_sample_field_of_the_wrong_length_raises() -> None:
    with pytest.raises(ValueError, match="neither the batch"):
        _cut(context=MetricContext(coil_maps=torch.rand(3, 4, 8, 8)))


def test_a_known_sample_mean_carries_its_count_and_travels_as_a_float() -> None:
    import pickle

    column = torch.tensor([3.0, float("nan")])
    value = KnownSampleMean.of(column, mean=3.0, known=1.0)
    assert value == 3.0 and value.known == 1.0 and value.samples is column
    assert type(pickle.loads(pickle.dumps(value))) is float


@pytest.mark.parametrize("leading", [_B, 1])
def test_the_held_slices_die_with_the_batch(leading) -> None:
    """A slot that kept its own key alive would hold the last batches' tensors on the device."""
    batch_memo.clear()
    held = [torch.rand(leading, 4, 8, 8), torch.rand(leading, 1, 8, 8)]
    p, _ = _pair()
    sample_inputs(p, held[1], (p, p), None, {"context": MetricContext(coil_maps=held[0])})
    slots = (f"per_sample:target:{_B}", f"per_sample:coil_maps:{_B}")
    assert all(batch_memo._SLOTS[name] for name in slots)
    held.clear()
    assert not any(batch_memo._SLOTS[name] for name in slots)


def test_slices_held_for_one_batch_size_do_not_answer_for_another() -> None:
    target = torch.rand(_B, 1, 8, 8)
    sample_inputs(torch.rand(_B, 1, 8, 8), target, (target, target), None, {})
    two = torch.rand(2, 1, 8, 8)
    with pytest.raises(ValueError, match="target has shape"):
        sample_inputs(two, target, (two, two), None, {})
