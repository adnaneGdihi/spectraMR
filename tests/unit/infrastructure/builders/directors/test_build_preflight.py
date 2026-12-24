"""``preflight_plane`` refuses what the plane cannot serve before the split or any dataset exists."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.infrastructure.builders.directors.build_preflight import (
    preflight_plane,
    refuse_whole_pool_of_a_trained_model,
)


def _director(*, group_balanced: bool) -> SimpleNamespace:
    data = SimpleNamespace(
        sampling=SimpleNamespace(group_balanced=group_balanced),
        modes=SimpleNamespace(infer=None),
        meta_learning=None,
        latent_diffusion=None,
    )

    def _no_split(*_a, **_k):
        raise AssertionError("the split ran after a refusal")

    return SimpleNamespace(_config=SimpleNamespace(data=data), _prepare_build=_no_split)


def test_a_group_balanced_arm_is_refused_before_the_split() -> None:
    with pytest.raises(PlaneRefused, match=r"data\.sampling\.group_balanced: false"):
        preflight_plane(_director(group_balanced=True))


def _settings(model_type: str, fraction: float, **data):
    from spectramr.config.settings import TrainingSettings
    from tests.unit.config.test_settings import _minimal_config

    raw = _minimal_config()
    raw["model"] = {**raw["model"], "model_type": model_type}
    raw["data"].update(data, split={"type": "random", "validation_fraction": fraction})
    return TrainingSettings.settings_from_dict(raw)


@pytest.mark.parametrize("split", ["val", "train"])
def test_planted_a_trained_arm_cannot_serve_its_whole_pool_through_make(monkeypatch, split) -> None:
    """``make_dataset`` builds validation only, which once skipped the parameter-free check."""
    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
    from spectramr.pipelines.make import make_dataset

    create = MagicMock()
    monkeypatch.setattr(DatasetInstantiator, "create_datasets", create)
    with pytest.raises(ValueError, match="model_type 'unet' is trained"):
        make_dataset(split=split, config=_settings("unet", 1.0))
    create.assert_not_called()


def test_a_solver_may_score_its_whole_pool_and_a_trained_model_a_part() -> None:
    refuse_whole_pool_of_a_trained_model(_settings("classical_recon", 1.0))
    refuse_whole_pool_of_a_trained_model(_settings("unet", 0.1))


@pytest.mark.parametrize("route", ["full_slice", "queue"])
def test_the_applied_placement_is_stamped_per_role(route) -> None:
    """A refusal at the mount must reach the record, or it says the GPU ran what the CPU did."""
    from spectramr.data.plane.device_placement import ChainPlacement
    from spectramr.data.splits.split_provenance import SplitProvenance
    from spectramr.infrastructure.builders.directors.build_preflight import mount_loader_chain

    director = SimpleNamespace(
        device="cuda",
        chain_steps={"train": (), "val": ()},
        chain_placement={
            "train": ChainPlacement("cuda", (), ("RandomFlip",)),
            "val": ChainPlacement("cpu", ("RandomFlip",), ()),
        },
        split_provenance=SplitProvenance(plane={"plane_spec_digest": "d"}),
    )
    from spectramr.data.plane import WeightedSampler

    started = []
    queue = SimpleNamespace(sampler=WeightedSampler(2, "pm"), subject_sampler=None)
    queue._plane_pops_patches = route == "queue"
    queue._initialize_subjects_iterable = lambda: started.append(1)
    loader = SimpleNamespace(collate_fn=None, dataset=queue)
    assert mount_loader_chain(director, loader, None, "train", route) is loader
    assert started == ([1] if route == "queue" else [])  # a host queue loads ahead from the build
    mount_loader_chain(director, loader, None, "val", "full_slice")
    plane = director.split_provenance.plane
    assert plane["plane_spec_digest"] == "d"
    reason = (
        "the WeightedSampler patch sampler reads a voxel map"
        if route == "queue"
        else "a meta-learning loader's task collate"
    )
    assert plane["chain"]["train"]["chain_device"] == f"cpu ({reason})"
    assert plane["chain"]["train"]["host_stages"] == ["RandomFlip"]
    assert plane["chain"]["val"]["chain_device"] == "cpu"
    assert loader.chain_stamp is plane["chain"]["val"]  # what a checkpoint operation reports


@pytest.mark.parametrize(("device", "warned"), [("cuda:0", 1), ("cpu", 0), (None, 0)])
def test_a_multi_domain_build_says_its_chains_stay_on_the_cpu(device, warned, caplog) -> None:
    from spectramr.data.plane.device_placement import ChainPlacement
    from spectramr.data.splits.split_provenance import SplitProvenance
    from spectramr.infrastructure.builders.directors.multi_domain import stamp_host_chains

    director = SimpleNamespace(device=device, split_provenance=SplitProvenance())
    sub = SimpleNamespace(chain_placement={"train": ChainPlacement("cpu (x)", ("RandomFlip",))})
    with caplog.at_level("WARNING"):
        stamp_host_chains(director, {"site_a": sub}, "train")
    assert len(caplog.records) == warned
    stamp = director.split_provenance.plane["chain"]["train"]
    assert stamp["chain_device"].startswith("cpu") and not stamp["device_stages"]
    assert ("balancer" in stamp["chain_device"]) is (device != "cpu")
    assert stamp["host_stages"] == {"site_a": ["RandomFlip"]}
