from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.loader import DEFAULT_DEVICE_PREFETCH
from spectramr.core.topology import RunTopology
from spectramr.data.builders.loader_plan import (
    LoaderPlan,
    manifest_pre_split,
    pin_memory_decision,
    resolve_loader_plan,
)


def _topology(cpus: float | None) -> RunTopology:
    return RunTopology(
        execution_mode="slurm",
        world_size=1,
        local_world_size=1,
        num_nodes=1,
        rank=0,
        local_rank=0,
        cpus_on_node=cpus,
    )


def _data(workers=4, persistent=True, pin=True, prefetch="auto", dataset_type="nifti", device_prefetch=0):
    loader = SimpleNamespace(
        num_workers=workers,
        persistent_workers=persistent,
        pin_memory=pin,
        prefetch_factor=prefetch,
        device_prefetch=device_prefetch,
        reserved_cores=0,
        multiprocessing_context="fork",
        worker_timeout_s=0.0,
    )
    return SimpleNamespace(
        loader=loader,
        dataset_type=dataset_type,
        slice_level_records=False,
        modes=SimpleNamespace(train=None),
    )


def _val(workers=0, device_prefetch=0):
    loader = SimpleNamespace(
        num_workers=workers, device_prefetch=device_prefetch, model_fields_set=set()
    )
    return SimpleNamespace(loader=loader)


def _plan(
    data=None,
    val=None,
    *,
    cpus=8,
    cuda=True,
    num_workers=None,
    persistent=None,
    pin=None,
    plain=False,
):
    return resolve_loader_plan(
        route="nifti",
        data_config=data or _data(),
        val_cfg=val,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
        topology=_topology(cpus),
        cuda_available=cuda,
        plain_loader=plain,
    )


def test_declared_counts_are_read_when_the_caller_passes_none() -> None:
    plan = _plan(_data(workers=3), _val(0))
    assert plan.train.workers == 3
    assert plan.val.workers == 0
    assert plan.persistent_train and not plan.persistent_val


def test_train_workers_are_clamped_to_the_rank_share() -> None:
    plan = _plan(_data(workers=16), cpus=4)
    assert plan.train.workers < 16
    assert plan.train.clamped


@pytest.mark.parametrize(
    ("requested", "cuda", "expected"),
    [(None, True, True), (None, False, False), (True, False, False), (False, True, False)],
)
def test_pin_is_cuda_gated(requested, cuda, expected) -> None:
    assert _plan(pin=requested, cuda=cuda).pin_memory is expected
    assert pin_memory_decision(requested, _data(), cuda_available=cuda) is expected


def test_persistence_is_off_with_no_workers_and_the_reason_says_why() -> None:
    plan = _plan(_data(workers=0, persistent=True), _val(0))
    assert not plan.persistent_train
    assert plan.worker_decisions()["train"]["persistent_reason"] == "num_workers=0"


def test_stamp_is_the_record_and_the_digest_follows_it() -> None:
    plan = _plan()
    assert isinstance(plan, LoaderPlan)
    assert plan.stamp()["route"] == "nifti"
    assert plan.digest() == _plan().digest()
    assert plan.digest() != _plan(_data(workers=1)).digest()


def test_device_prefetch_is_read_and_stamped() -> None:
    plan = _plan(_data(device_prefetch=2))
    assert plan.device_prefetch == 2
    assert plan.stamp()["device_prefetch"] == 2
    assert plan.digest() != _plan().digest()
    assert _plan().stamp()["device_prefetch"] == 0


def test_val_device_prefetch_is_read_and_stamped_under_val() -> None:
    plan = _plan(val=_val(device_prefetch=3))
    assert plan.val_device_prefetch == 3
    assert plan.stamp()["val"]["device_prefetch"] == 3
    assert plan.digest() != _plan().digest()
    # Without a validation block the plan stamps the schema default.
    assert _plan().stamp()["val"]["device_prefetch"] == DEFAULT_DEVICE_PREFETCH


@pytest.mark.parametrize(
    ("dataset_type", "route", "expected"),
    [
        ("kspace", "kspace", True),
        ("mrixfields", "mrixfields", True),
        ("image", "image_folder", False),
        ("synthetic", "synthetic", False),
        ("npy_slice", "npy_slice", False),
    ],
)
def test_only_a_manifest_pool_route_is_pre_split(dataset_type, route, expected) -> None:
    """The director and the leakage audit both ask this; a self-indexed type or the image
    folder builds and splits its own records."""
    assert manifest_pre_split(SimpleNamespace(dataset_type=dataset_type), route) is expected
