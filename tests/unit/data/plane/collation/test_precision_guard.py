"""The plane batch-exit precision check against ``data/collation/precision_guard.py``."""

from __future__ import annotations

import itertools

import pytest
import torch

from spectramr.data.batch_fields import PAIR_MARKER
from spectramr.data.batch_types import TrainingBatch
from spectramr.data.collation import precision_guard as owner
from spectramr.data.collation.device_lift import hold_as_pair, rebuild_from_pair
from spectramr.data.collation.strategies import ImageCollateStrategy as OwnerImage
from spectramr.data.plane._native import native
from spectramr.data.plane.collation import precision_guard as plane
from spectramr.data.plane.collation.image import ImageCollateStrategy
from spectramr.data.precision import PrecisionPlan
from tests.unit.data.plane._parity_bindings import parity_only
from tests.unit.data.plane.collation._same import assert_same

PLANS = [
    PrecisionPlan("single"),
    PrecisionPlan("double"),
    PrecisionPlan("double", torch.float32),
    PrecisionPlan("half"),
    PrecisionPlan("header"),
]
DTYPES = [torch.float16, torch.float32, torch.float64, torch.complex64, torch.complex128]


def _outcome(check, batch, plan):
    try:
        check(batch, plan)
    except Exception as e:
        return type(e), str(e)
    return None


def _batches(dtype):
    t = torch.zeros(2, 1, 4, 4, dtype=dtype)
    yield {"input": t, "mask": torch.ones(2, 4, dtype=torch.int64)}
    yield {"target": {"data": t}, "kspace": t}
    yield TrainingBatch(input=t, target=t, metadata={"masked_kspace": t})
    yield None


@pytest.mark.parametrize("plan, dtype", list(itertools.product(PLANS, DTYPES)))
def test_same_pass_or_raise_as_the_owner(plan, dtype):
    for batch in _batches(dtype):
        assert _outcome(plane.check_batch_precision, batch, plan) == _outcome(
            owner.check_batch_precision, batch, plan
        )


_HALF = PrecisionPlan("half", served_complex=frozenset({"kspace"}), kspace_normalized=True)


def _half_pair_items():
    g = torch.Generator().manual_seed(0)
    return [
        {
            "kspace": hold_as_pair(torch.randn(2, 4, 6, generator=g, dtype=torch.complex64)),
            "input": torch.randn(1, 4, 6, generator=g).half(),
            PAIR_MARKER: "kspace",
        }
        for _ in range(3)
    ]


@parity_only("rebuild_from_pair_into", owner="crates/spectramr_io/src/py/precision.rs")
def test_the_native_pair_rebuild_is_the_owners():
    items = _half_pair_items()
    got = plane.PrecisionGuardedCollate(ImageCollateStrategy().collate, _HALF)(items)
    want = owner.PrecisionGuardedCollate(OwnerImage().collate, _HALF)(items)
    rebuilt = torch.empty(3, 2, 4, 6, dtype=torch.complex64)
    native.rebuild_from_pair_into(got["kspace"].numpy(), rebuilt.numpy())
    assert_same(rebuilt, rebuild_from_pair(want["kspace"], torch.float32))


def test_guarded_collate_and_half_pairs():
    items = _half_pair_items()
    got = plane.PrecisionGuardedCollate(ImageCollateStrategy().collate, _HALF)(items)
    want = owner.PrecisionGuardedCollate(OwnerImage().collate, _HALF)(items)
    assert_same(got, want)
    single = PrecisionPlan("single")
    with pytest.raises(TypeError) as mine:
        plane.PrecisionGuardedCollate(ImageCollateStrategy().collate, single)(items)
    with pytest.raises(TypeError) as theirs:
        owner.PrecisionGuardedCollate(OwnerImage().collate, single)(items)
    assert str(mine.value) == str(theirs.value)
    assert plane.guard_collate(plane.guard_collate(len)).collate is len
    assert plane.CHECKED_KEYS == owner.CHECKED_KEYS


def test_the_guard_refuses_an_in_place_write_through_a_dataset_link(tmp_path):
    from tests.unit.data.plane.test_collate_characterisation import (
        fastmri_dataset,
        fastmri_files,
    )

    s = fastmri_dataset(fastmri_files(tmp_path))[0]
    guarded = plane.PrecisionGuardedCollate(lambda samples: samples, PrecisionPlan("header"))
    assert guarded([s]) == [s]
    s["target"].data.add_(1)
    with pytest.raises(RuntimeError, match="make that op out-of-place"):
        guarded([s])
