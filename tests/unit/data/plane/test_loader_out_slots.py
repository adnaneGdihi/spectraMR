"""A pinned plane pass collates straight into its slab (``out_slots``) when the collate has a
``layout``; no batch is rewritten while it, or a view of it, is alive. Without CUDA the slab is
pageable: the pass is the same, only the page-lock is off."""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch

plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from spectramr.data.plane import collation  # noqa: E402
from spectramr.data.plane import loader as loader_mod  # noqa: E402

#: Item extent by index: batches of 3 differ in shape, and the last holds one item.
SIZES = [8, 8, 8, 5, 5, 5, 9, 9, 9, 8]


class _Items(torch.utils.data.Dataset):
    """``target`` is ``input``'s own tensor, as a dataset link leaves it."""

    def __len__(self) -> int:
        return len(SIZES)

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        k = torch.randn(2, SIZES[i], 7, dtype=torch.complex64, generator=g)
        return {"input": k, "target": k, "mask": k.real[:1] > 0, "file_id": f"s{i}"}


def _guarded(**kw):
    return collation.guard_collate(collation.ImageCollateStrategy(**kw).collate)


@pytest.fixture
def passes(monkeypatch):
    """Record each pass's keywords and the pass itself; drop only the page-lock without CUDA."""
    seen, real = [], loader_mod.native

    class _Native:
        def __getattr__(self, name):
            return getattr(real, name)

        def plane_item_pass(self, *args, **kw):
            live = real.plane_item_pass(
                *args, **{**kw, "pin": kw["pin"] and torch.cuda.is_available()}
            )
            seen.append((kw, live))
            return live

    monkeypatch.setattr(loader_mod, "native", _Native())
    return seen


def _loader(collate, workers=0, pin=True):
    loader = plane.SubjectsLoader(
        _Items(), batch_size=3, num_workers=workers, collate_fn=collate, pin_memory=pin
    )
    loader.draw_role = "train"
    return loader


def _want(batch):
    return [_Items()[int(name[1:])] for name in batch["file_id"]]


def _assert_values(batch):
    for key in ("input", "target", "mask"):
        want = torch.stack([item[key] for item in _want(batch)])
        assert batch[key].dtype == want.dtype and torch.equal(batch[key].cpu(), want), key


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("keep", [1, 2], ids=["all_held", "every_other_freed"])
def test_a_held_batch_keeps_its_values_while_later_ones_are_collated(passes, workers, keep):
    held = []
    for _ in range(3):  # freed buffers go back to the allocator and serve later passes
        for n, batch in enumerate(_loader(_guarded(), workers)):
            _assert_values(batch)
            if n % keep == 0:
                held.append(batch)
            del batch
    assert len(held[-1]["file_id"]) == (1 if keep == 1 else 3)
    for batch in held:
        _assert_values(batch)
    spans = sorted(
        (s.data_ptr(), s.data_ptr() + s.nbytes())
        for s in (batch["input"].untyped_storage() for batch in held)
    )
    assert all(a[1] <= b[0] for a, b in pairwise(spans))
    assert {live.applied_mode for _, live in passes} == {"out_slots"}


@pytest.mark.parametrize("workers", [0, 2])
def test_a_view_alone_keeps_its_batchs_buffer(passes, workers):
    views = [(b["file_id"], b["input"][-1, 0]) for b in _loader(_guarded(), workers)]
    for names, view in views:
        assert torch.equal(view, _Items()[int(names[-1][1:])]["input"][0])


def test_linked_keys_stay_one_buffer_and_are_not_given_two_slots(passes):
    assert set(_guarded().layout([_Items()[0]])) == {"input", "mask"}
    for batch in _loader(_guarded()):
        assert batch["target"].data_ptr() == batch["input"].data_ptr()


def test_keys_of_one_tensor_collated_to_different_shapes_each_get_a_slot(passes):
    class _Slabs(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 3

        def __getitem__(self, i):
            slab = torch.randn(2, 6, 7, 3, generator=torch.Generator().manual_seed(i))
            return {"input": slab, "target": slab}

    slab = collation.SlabCollateStrategy(target_mode="middle")
    items = [_Slabs()[i] for i in range(3)]
    want = slab.collate(items)
    assert want["input"].shape != want["target"].shape
    assert set(slab.layout(items)) == {"input", "target"}
    loader = plane.SubjectsLoader(
        _Slabs(), batch_size=3, collate_fn=collation.guard_collate(slab.collate), pin_memory=True
    )
    loader.draw_role = "train"
    (batch,) = loader
    assert all(torch.equal(batch[k], want[k]) for k in ("input", "target"))
    assert (
        batch["input"].untyped_storage().data_ptr() == batch["target"].untyped_storage().data_ptr()
    )


def test_slots_are_asked_for_only_by_a_pinned_pass_whose_collate_has_a_layout(passes):
    robust = collation.guard_collate(collation.RobustCollateStrategy().collate)
    assert not hasattr(robust, "layout")
    for collate, pin in ((_guarded(), True), (_guarded(), False), (robust, True)):
        next(iter(_loader(collate, pin=pin)))
    assert [kw["out_slots"] for kw, _ in passes] == [True, False, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning needs CUDA")
@pytest.mark.parametrize("workers", [0, 2])
def test_a_pinned_slab_is_not_reused_before_its_device_copies_finish(passes, workers):
    moved = []
    for _ in range(4):
        for batch in _loader(_guarded(), workers):
            assert batch["input"].is_pinned() and batch["mask"].is_pinned()
            moved.append(
                {
                    k: v.to("cuda", non_blocking=True) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
            )
            del batch
    for batch in moved:
        _assert_values(batch)
    assert {live.applied_mode for _, live in passes} == {"out_slots"}
