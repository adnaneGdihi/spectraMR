"""The loader-plan -> plane ``SubjectsLoader`` kwarg map, and the loader's Python pin step."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

pytest.importorskip("spectramr_io")

import spectramr.data.plane as plane
from spectramr.config.schemas.data.loader import DEFAULT_DEVICE_PREFETCH
from spectramr.core.worker_policy import WorkerDecision
from spectramr.data.builders.loader_plan import LoaderPlan
from spectramr.data.plane.loader_kwargs import (
    NOT_APPLICABLE,
    plane_loader_kwargs,
    plane_loader_stamp,
    with_draw_role,
)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning needs a CUDA host")


def _decision(workers: int) -> WorkerDecision:
    return WorkerDecision(workers, workers, None, False, "test", 0)


def _plan(train=0, val=0, *, pin=False, prefetch=2, persistent=False, device_prefetch=0) -> LoaderPlan:
    return LoaderPlan(
        route="kspace",
        train=_decision(train),
        val=_decision(val),
        persistent_train=persistent and train > 0,
        persistent_val=persistent and val > 0,
        pin_memory=pin,
        prefetch_factor=prefetch,
        device_prefetch=device_prefetch,
        worker_options={"multiprocessing_context": "forkserver", "worker_timeout_s": 1800.0},
        persistent_requested=persistent,
        plain_loader=False,
        sampler_shuffle=True,
        sampler_overrides={},
        volume_ordered=False,
    )


#: (plan, role, kwargs).
TABLE = [
    (_plan(), "train", {"num_workers": 0, "pin_memory": False}),
    (
        _plan(3, 1, prefetch=4),
        "train",
        {"num_workers": 3, "pin_memory": False, "prefetch_factor": 4},
    ),
    (_plan(3, 1, prefetch=4), "val", {"num_workers": 1, "pin_memory": False, "prefetch_factor": 4}),
    (_plan(2, 0, pin=True), "val", {"num_workers": 0, "pin_memory": True}),
    (
        _plan(2, 2, persistent=True),
        "train",
        {"num_workers": 2, "pin_memory": False, "prefetch_factor": 2},
    ),
]


def _dataset(n=4):
    return plane.SubjectsDataset(
        [
            plane.Subject(t1=plane.ScalarImage(tensor=torch.full((1, 4, 4, 1), float(i))))
            for i in range(n)
        ]
    )


@pytest.mark.parametrize(("plan", "role", "want"), TABLE)
def test_the_plan_maps_to_kwargs_the_plane_loader_accepts(plan, role, want):
    kwargs = plane_loader_kwargs(plan, role)
    assert kwargs == want
    loader = plane.SubjectsLoader(_dataset(), batch_size=2, **kwargs)
    assert (loader.num_workers, loader.pin_memory) == (want["num_workers"], want["pin_memory"])
    assert loader.draw_role is None and with_draw_role(loader, role).draw_role == role


def test_an_unknown_role_is_refused():
    with pytest.raises(ValueError, match="test"):
        plane_loader_kwargs(_plan(), "test")
    with pytest.raises(ValueError, match="test"):
        with_draw_role(plane.SubjectsLoader(_dataset()), "test")
    with pytest.raises(ValueError, match="test"):
        plane.SubjectsLoader(_dataset()).draw_role = "test"


def test_the_stamp_records_the_process_knobs_as_not_applicable():
    stamp = plane_loader_stamp(_plan(3, 1, pin=True, prefetch=4, persistent=True))
    assert stamp["threads"] == {"train": 3, "val": 1}
    assert stamp["window"] == {"train": 12, "val": 4}
    assert stamp["prefetch_factor"] == {"train": 4, "val": 4}
    assert stamp["window_unit"] == {"train": "batches", "val": "batches"}
    assert plane_loader_stamp(_plan(0, 2))["prefetch_factor"] == {"train": None, "val": 2}
    assert stamp["pin_memory"] == "one pinned slab per batch, in the pass"
    assert stamp["device_prefetch"] == 0
    assert plane_loader_stamp(_plan(device_prefetch=3))["device_prefetch"] == 3
    assert stamp["persistent_workers"] == {"requested": True, "applied": NOT_APPLICABLE}
    assert stamp["multiprocessing_context"] == stamp["worker_timeout_s"] == NOT_APPLICABLE


def test_the_stamp_carries_only_the_roles_built():
    stamp = plane_loader_stamp(_plan(3, 1, prefetch=4), ("val",))
    for key in ("threads", "prefetch_factor", "window", "window_unit"):
        assert list(stamp[key]) == ["val"], key


def test_a_pinned_loader_keeps_the_strategy_reachable_through_self():
    class _Strategy:
        def collate(self, batch):
            return batch

    strategy = _Strategy()
    loader = plane.SubjectsLoader(_dataset(), collate_fn=strategy.collate, pin_memory=True)
    assert loader.collate_fn.__self__ is strategy


@CUDA
def test_a_pinned_loader_hands_back_pinned_batches():
    kwargs = plane_loader_kwargs(_plan(0, 2, pin=True), "val")
    loader = plane.SubjectsLoader(_dataset(), batch_size=2, **kwargs)
    batches = list(loader)
    assert len(batches) == 2
    assert all(b["t1"]["data"].is_pinned() for b in batches)


@CUDA
def test_aliased_keys_stay_one_pinned_storage_and_pinned_ones_are_not_copied():
    pinned = torch.zeros(2, 3).pin_memory()

    def collate(samples):
        x = torch.cat([s["t1"]["data"] for s in samples])
        return {"input": x, "kspace": x[:, :1], "ready": pinned}

    loader = plane.SubjectsLoader(_dataset(), batch_size=2, collate_fn=collate, pin_memory=True)
    for b in loader:
        assert b["input"].is_pinned() and b["kspace"].data_ptr() == b["input"].data_ptr()
        assert b["ready"].data_ptr() == pinned.data_ptr()


def test_the_stamp_records_the_validation_device_prefetch():
    assert plane_loader_stamp(_plan())["val_device_prefetch"] == DEFAULT_DEVICE_PREFETCH
    assert plane_loader_stamp(replace(_plan(), val_device_prefetch=0))["val_device_prefetch"] == 0
    assert plane_loader_stamp(replace(_plan(), val_device_prefetch=2))["val_device_prefetch"] == 2
