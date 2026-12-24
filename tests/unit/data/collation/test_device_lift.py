"""The batch-level device hook: held float16 back to compute after the feed."""

from __future__ import annotations

import types

import pytest
import torch

from spectramr.data import batch_types
from spectramr.data import plane as vol
from spectramr.data.batch_fields import PAIR_MARKER
from spectramr.data.batch_types import BatchAdapter, TrainingBatch
from spectramr.data.chain.chain_compose import _compose_copying_once
from spectramr.data.collation import device_lift
from spectramr.data.collation.device_lift import hold_as_pair, rebuild_from_pair
from spectramr.data.collation.strategies import ImageCollateStrategy
from spectramr.data.precision import PrecisionPlan, configure_precision

_HALF = PrecisionPlan(
    "half", served_complex=frozenset({"kspace", "masked_kspace"}), kspace_normalized=True
)


@pytest.fixture(autouse=True)
def _restore_plan():
    yield
    configure_precision(PrecisionPlan())


def _subject(seed: int) -> vol.Subject:
    g = torch.Generator().manual_seed(seed)
    image = torch.rand(1, 8, 6, 1, generator=g) * 3
    kspace = torch.randn(4, 8, 6, generator=g, dtype=torch.complex64)
    return vol.Subject(
        input=vol.ScalarImage(tensor=image), target=vol.ScalarImage(tensor=image * 2), kspace=kspace
    )


def _through_loader(subjects: list[vol.Subject]) -> TrainingBatch:
    chain = _compose_copying_once([vol.Lambda(lambda x: x)])
    items = [chain(s) for s in subjects]
    batch = BatchAdapter.from_dict(ImageCollateStrategy().collate(items))
    return device_lift.lift_on_device(batch)


@pytest.mark.parametrize("plan", [PrecisionPlan(), PrecisionPlan("double")])
def test_default_and_data_only_double_return_the_batch_untouched(plan) -> None:
    configure_precision(plan)
    batch = TrainingBatch(
        input=torch.rand(2, 1, 4, 4), target=torch.rand(2, 1, 4, 4), metadata={"k": torch.ones(2)}
    )
    moved = device_lift.lift_on_device(batch)
    assert moved.input is batch.input and moved.target is batch.target
    assert moved.metadata["k"] is batch.metadata["k"]
    assert device_lift.lift_on_device(moved) is moved


def test_a_half_image_batch_arrives_at_compute_equal_to_one_float16_round_trip() -> None:
    configure_precision(_HALF)
    subjects = [_subject(0), _subject(1)]
    expected = torch.stack([s["input"].data.clone() for s in subjects])
    batch = _through_loader(subjects)
    assert batch.input.dtype == torch.float32
    assert torch.equal(batch.input, expected.half().float())


def test_a_half_complex_batch_is_held_in_half_the_bytes_and_rebuilt_on_the_device() -> None:
    configure_precision(_HALF)
    subjects = [_subject(0), _subject(1)]
    kspace = torch.stack([s["kspace"].clone() for s in subjects])
    chain = _compose_copying_once([vol.Lambda(lambda x: x)])
    held = [chain(s) for s in subjects]
    assert held[0][PAIR_MARKER] == "kspace"
    assert held[0]["kspace"].dtype == torch.float16
    assert held[0]["kspace"].nbytes * 2 == kspace[0].nbytes
    batch = device_lift.lift_on_device(
        BatchAdapter.from_dict(ImageCollateStrategy().collate(held))
    )
    assert PAIR_MARKER not in batch.metadata
    rebuilt = batch.metadata["kspace"]
    assert rebuilt.dtype == torch.complex64 and rebuilt.shape == kspace.shape
    reference = torch.complex(kspace.real.half().float(), kspace.imag.half().float())
    assert torch.equal(rebuilt, reference)


def test_pair_round_trip_keeps_the_channel_axis_for_volumes() -> None:
    x = torch.randn(3, 5, 4, 2, dtype=torch.complex64)
    pair = hold_as_pair(x)
    assert pair.shape == (6, 5, 4, 2)
    assert torch.equal(pair[1], x[0].imag.half()) and torch.equal(pair[2], x[1].real.half())
    back = rebuild_from_pair(pair.unsqueeze(0), torch.float32)[0]
    assert torch.equal(back, torch.complex(x.real.half().float(), x.imag.half().float()))


def test_a_dropped_marker_raises_on_float16_at_a_complex_key() -> None:
    configure_precision(_HALF)
    chain = _compose_copying_once([vol.Lambda(lambda x: x)])
    items = [chain(_subject(0))]
    collated = ImageCollateStrategy().collate(items)
    del collated[PAIR_MARKER]
    with pytest.raises(TypeError, match="dropped the marker"):
        device_lift.lift_on_device(BatchAdapter.from_dict(collated))


def test_a_marker_naming_a_key_the_batch_lost_raises() -> None:
    configure_precision(_HALF)
    batch = TrainingBatch(
        input=torch.ones(1, 1, 2, 2, dtype=torch.float16),
        target=None,
        metadata={PAIR_MARKER: ["kspace"]},
    )
    with pytest.raises(KeyError, match="does not carry"):
        device_lift.lift_on_device(batch)


def test_half_refuses_served_kspace_that_is_not_normalized_at_the_chain_exit() -> None:
    configure_precision(PrecisionPlan("half"))
    chain = _compose_copying_once([vol.Lambda(lambda x: x)])
    with pytest.raises(ValueError, match="without k-space normalization"):
        chain(_subject(0))


def test_header_lifts_bfloat16_without_pairs() -> None:
    configure_precision(PrecisionPlan("header"))
    batch = TrainingBatch(
        input=torch.ones(1, 1, 2, 2, dtype=torch.bfloat16), target=torch.ones(1, 1, 2, 2)
    )
    moved = device_lift.lift_on_device(batch)
    assert moved.input.dtype == torch.float32 and moved.target is batch.target


def test_nested_float16_is_lifted_and_a_variable_shape_pair_is_rebuilt_per_sample() -> None:
    configure_precision(_HALF)
    ks = [torch.randn(2, 4, 3, dtype=torch.complex64), torch.randn(2, 5, 3, dtype=torch.complex64)]
    raw = TrainingBatch(
        input=torch.ones(1, 1, 2, 2),
        target=None,
        metadata={
            "image": {"data": torch.ones(1, 2, dtype=torch.float16), "affine": torch.eye(4)},
            "extra": [torch.ones(2, dtype=torch.float16)],
            "kspace": [hold_as_pair(k) for k in ks],
            PAIR_MARKER: ["kspace"],
        },
    )
    batch = device_lift.lift_on_device(raw)
    assert batch.metadata["image"]["data"].dtype == torch.float32
    assert batch.metadata["extra"][0].dtype == torch.float32
    for got, k in zip(batch.metadata["kspace"], ks, strict=True):
        assert torch.equal(got, torch.complex(k.real.half().float(), k.imag.half().float()))


class _SeenError(Exception):
    pass


def _spy(monkeypatch, module) -> list:
    calls: list = []

    def spy(batch):
        calls.append(batch)
        raise _SeenError

    monkeypatch.setattr(module, "lift_on_device", spy)
    return calls


def test_validation_staging_runs_the_hook(monkeypatch) -> None:
    from spectramr.pipelines.training.validation import staging

    calls = _spy(monkeypatch, staging)
    batch = {"input": torch.ones(1, 1, 2, 2), "target": torch.ones(1, 1, 2, 2)}
    with pytest.raises(_SeenError):
        staging._stage_validation_batch(batch, object(), None)
    assert len(calls) == 1 and isinstance(calls[0], batch_types.TrainingBatch)


def test_the_training_step_runs_the_hook(monkeypatch) -> None:
    from spectramr.pipelines.training.loop import step
    from spectramr.pipelines.training.loop.step import train_one_step

    calls = _spy(monkeypatch, step)

    class _Ctx(types.SimpleNamespace):
        def __getattr__(self, name):
            return None

    ctx = _Ctx(
        batch={"input": torch.ones(1, 1, 2, 2), "target": torch.ones(1, 1, 2, 2)},
        pipeline=types.SimpleNamespace(device="cpu"),
        strategy=object(),
        nonfinite_monitor=types.SimpleNamespace(resolve=lambda: None),
    )
    with pytest.raises(_SeenError):
        train_one_step(ctx, 0)
    assert len(calls) == 1
