"""``DataPipelineDirector.build_dataloaders`` on a synthetic fastMRI copy of an unmodified
arm: the plane loader pair, one spec validation, the digest in the provenance, one batch per
loader; and an arm the plane refuses raises before any dataset is built."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("spectramr_io")

import spectramr.data.plane as plane
from spectramr.config.settings import TrainingSettings
from spectramr.core import seeding
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.plane import queue as plane_queue
from spectramr.data.plane_spec import validate
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)
from tests.integration.plane._batches import C, H, S, W
from tests.utils import h5_fixture as h5fx
from tests.utils.manifest_v1 import build_fastmri_brain_manifest

ACTIVE = Path(__file__).resolve().parents[5] / "experiments/active"
ARM = ACTIVE / "experiment_12_pinn_reconstruction.yaml"
#: Coil mode "none"; the inert-option test adds num_virtual_coils=2, which nothing reads.
INERT_ARM = ACTIVE / "experiment_11e_nafnet_fourier.yaml"


def write_arm(arm: Path, tmp_path: Path, **data_edits: Any) -> Path:
    """``arm`` over three synthetic multi-coil files (two train, one val), each side a crate-built
    v1 manifest of its own tree, and its outputs under ``tmp_path``."""
    rng = np.random.default_rng(0)

    def write(path: Path) -> None:
        k = rng.standard_normal((S, C, H, W)) + 1j * rng.standard_normal((S, C, H, W))
        with h5fx.File(path, "w") as f:
            f.create_dataset("kspace", data=k.astype(np.complex64))

    sides = {"train": ["1001", "1002"], "val": ["1003"]}
    manifests = {
        side: str(
            build_fastmri_brain_manifest(
                tmp_path / side, [("train", "AXT1", i) for i in ids], writer=write
            )
        )
        for side, ids in sides.items()
    }
    cfg = yaml.safe_load(arm.read_text())
    cfg["data"].pop("datasets", None)  # the arm's corpus, replaced by ``source`` below
    cfg["data"]["source"] = {
        "root": str(tmp_path),
        "index_path": manifests["train"],
        "validation_index_path": manifests["val"],
    }
    cfg["data"].update(data_edits)
    cfg["training"]["output_dir"] = str(tmp_path / "out")
    cfg["logging"]["sinks"]["dir"] = str(tmp_path / "logs")
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _settings(tmp_path: Path, arm: Path = ARM, **data_edits) -> TrainingSettings:
    """The arm with its corpus replaced by three synthetic multi-coil files (two train, one val)."""
    return TrainingSettings.from_yaml(write_arm(arm, tmp_path, **data_edits))


@pytest.fixture
def validations(monkeypatch):
    calls = []
    real = validate.validate_plane_spec

    def counted(spec):
        calls.append(spec)
        return real(spec)

    monkeypatch.setattr(validate, "validate_plane_spec", counted)
    return calls


def _install_seed_plan(monkeypatch, settings) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan.for_data(settings))


def test_the_arm_returns_a_plane_loader_pair_and_draws_a_batch_from_each(
    tmp_path, monkeypatch, validations
):
    settings = _settings(tmp_path)
    _install_seed_plan(monkeypatch, settings)
    director = DataPipelineDirector(settings)
    train, val = director.build_dataloaders()

    assert isinstance(train, plane.SubjectsLoader) and isinstance(val, plane.SubjectsLoader)
    assert isinstance(train.dataset, plane.Queue) and train.num_workers == 0 and train.drop_last
    assert validations == [director.plane_spec]
    stamp = director.split_provenance.plane
    assert stamp["plane_spec_digest"] == director.plane_spec.digest()
    assert stamp["patches"] == director.patch_plan.resolution()
    assert stamp["loader"]["threads"]["train"] == director.loader_plan.train.workers
    assert director.split_provenance.to_json()["plane"] == stamp
    queue = train.dataset
    assert stamp["loader"]["prefetch_factor"]["train"] == queue.subject_prefetch
    assert stamp["loader"]["window"]["train"] == queue.num_workers * (queue.subject_prefetch or 1)
    assert stamp["loader"]["window_unit"]["train"] == "subject visits"

    batch = next(iter(train))
    assert batch["input"].shape[0] == settings.data.loader.batch_size
    assert next(iter(val))["input"].shape[0] >= 1


@pytest.mark.parametrize(("side", "roles"), [("val_only", ["val"]), ("train_only", ["train"])])
def test_a_one_sided_build_stamps_only_the_loader_it_builds(tmp_path, monkeypatch, side, roles):
    settings = _settings(tmp_path)
    _install_seed_plan(monkeypatch, settings)
    director = DataPipelineDirector(settings)
    director.build_dataloaders(**{side: True})
    loader = director.split_provenance.plane["loader"]
    for key in ("threads", "prefetch_factor", "window", "window_unit"):
        assert list(loader[key]) == roles, key


def test_a_wrapped_arm_is_refused_before_any_dataset_is_built(tmp_path, monkeypatch, validations):
    def built(*_a, **_k):
        raise AssertionError("a dataset was built for a refused arm")

    from spectramr.infrastructure.builders.directors import build_preflight as module

    monkeypatch.setattr(DatasetInstantiator, "create_datasets", staticmethod(built))
    monkeypatch.setattr(module, "optional_wrappers_declared", lambda _data: ("unported",))
    with pytest.raises(PlaneRefused) as err:
        DataPipelineDirector(_settings(tmp_path)).build_dataloaders()
    assert (err.value.area, err.value.kind) == ("wrapper", "unported")
    assert validations == []


def test_a_meta_learning_arm_on_the_queue_route_is_refused_by_name(tmp_path, monkeypatch):
    settings = _settings(tmp_path, meta_learning={"enabled": True})
    _install_seed_plan(monkeypatch, settings)
    with pytest.raises(PlaneRefused) as err:
        DataPipelineDirector(settings).build_dataloaders()
    assert (err.value.area, err.value.kind) == ("wrapper", "meta_learning")


def test_a_spec_rust_refuses_is_refused_before_any_dataset_is_built(tmp_path, monkeypatch):
    def built(*_a, **_k):
        raise AssertionError("a dataset was built for a refused spec")

    def refused(_spec):
        raise PlaneRefused("stage", "Planted", None, "planted refusal")

    monkeypatch.setattr(DatasetInstantiator, "create_datasets", staticmethod(built))
    monkeypatch.setattr(validate, "validate_plane_spec", refused)
    director = DataPipelineDirector(_settings(tmp_path))
    with pytest.raises(PlaneRefused, match="Planted"):
        director.build_dataloaders()
    assert getattr(director, "plane_spec", None) is None


def test_an_option_nothing_reads_is_refused_at_spec_build_before_any_dataset(
    tmp_path, monkeypatch, validations
):
    def built(*_a, **_k):
        raise AssertionError("a dataset was built for a refused arm")

    monkeypatch.setattr(DatasetInstantiator, "create_datasets", staticmethod(built))
    inert = {"processing_mode": "none", "num_virtual_coils": 2}
    director = DataPipelineDirector(_settings(tmp_path, INERT_ARM, coils=inert))
    with pytest.raises(ValueError, match=r"^\[UniversalMRIDataset\] num_virtual_coils=2 with"):
        director.build_dataloaders()
    assert validations == [] and director.plane_spec is None


@pytest.mark.parametrize("build", ["build_multi_domain_dataloaders", "build_multi_domain_val_loader"])
def test_a_multi_domain_arm_is_refused_on_two_ranks_before_any_dataset(
    tmp_path, monkeypatch, build
):
    from spectramr.core import parallel_groups

    monkeypatch.setattr(parallel_groups, "dp_world_size", lambda: 2)
    with pytest.raises(PlaneRefused) as err:
        getattr(DataPipelineDirector(_settings(tmp_path)), build)()
    assert (err.value.area, err.value.kind) == ("loader", "multi_domain_ranks")


def test_two_ranks_split_the_built_train_loader(tmp_path, monkeypatch):
    from spectramr.data.builders.data_loader_builder import wrap_with_distributed_sampler

    settings = _settings(tmp_path)
    _install_seed_plan(monkeypatch, settings)
    served = []
    for rank in (0, 1):
        train, val = DataPipelineDirector(settings).build_dataloaders()
        whole = cast(Any, train.dataset).num_subjects
        kw: dict[str, Any] = {"seed": 0, "num_replicas": 2, "rank": rank}
        train = wrap_with_distributed_sampler(train, **kw)
        queue = cast(Any, train.dataset)
        served.append(queue._pass_order(0, 7))
        # One validation item cannot serve two ranks.
        assert len(cast(Any, val.dataset)) == 1
        with pytest.raises(ValueError, match="shard_across_ranks: false"):
            wrap_with_distributed_sampler(val, evaluation=True, **kw)
        assert next(iter(train)) is not None
        queue.close()
    assert {i for rank in served for i in rank} == set(range(whole))
    assert len(served[0]) == len(served[1])


def _tensor_signature(batch) -> dict:
    return {k: (tuple(v.shape), v.dtype) for k, v in batch.items() if hasattr(v, "shape")}


#: ``data.expose`` keys the wrapper attaches to a k-space item (the grid needs a plain tensor).
EXPOSED = {"scanner_id": True, "site_id": True, "field_strength": True}


def test_an_expose_arm_is_served_with_its_keys(tmp_path, monkeypatch):
    from spectramr.data.plane.datasets.sfc_keys import SFCConformalFMRIKeysWrapper

    settings = _settings(tmp_path, expose=EXPOSED)
    _install_seed_plan(monkeypatch, settings)
    train, val = DataPipelineDirector(settings).build_dataloaders()

    assert isinstance(val.dataset, SFCConformalFMRIKeysWrapper)
    assert isinstance(train.dataset, plane_queue.Queue)
    assert isinstance(train.dataset.subjects_dataset, SFCConformalFMRIKeysWrapper)
    got = next(iter(val))
    assert set(EXPOSED) <= set(got)
    batch = next(iter(train))
    assert batch["field_strength"].flatten().tolist() == [settings.physics.field_strength] * len(
        batch["field_strength"]
    )


def test_a_multi_domain_arm_builds_one_plane_loader_per_domain(tmp_path, monkeypatch):
    source = _settings(tmp_path).data.source
    domain = {"index_path": source.index_path, "validation_index_path": source.validation_index_path}
    domains = [{"name": "a", **domain}, {"name": "b", **domain}]
    settings = _settings(
        tmp_path, multi_domain={"enabled": True, "balancing": "domain_labelled", "domains": domains}
    )
    _install_seed_plan(monkeypatch, settings)
    director = DataPipelineDirector(settings)
    balancer = director.build_multi_domain_dataloaders(num_workers=0)
    chained = director.build_multi_domain_val_loader(num_workers=0)
    chained.on_site = lambda _site: None

    assert sorted(balancer.loaders) == ["a", "b"]
    assert all(isinstance(loader, plane.SubjectsLoader) for loader in balancer.loaders.values())
    assert _tensor_signature(next(iter(balancer)))
    assert _tensor_signature(next(iter(chained)))


def test_a_latent_diffusion_arm_encodes_each_plane_item_through_the_director(
    tmp_path, monkeypatch
):
    """``data.latent_diffusion`` is served: both loaders' items carry the encoder's latent as a
    plane image, and the encoder is called on the plane Subject's input."""
    from spectramr.data.builders.lazy_encode import LazyEncodeWrapper

    checkpoint = tmp_path / "stage1.pt"
    torch.save(torch.nn.Identity(), str(checkpoint))
    settings = _settings(
        tmp_path,
        latent_diffusion={"enabled": True, "stage1_checkpoint": str(checkpoint)},
    )
    _install_seed_plan(monkeypatch, settings)
    seen: list[type] = []
    real = LazyEncodeWrapper._extract_input

    def _spy(sample):
        seen.append(type(sample))
        return real(sample)

    monkeypatch.setattr(LazyEncodeWrapper, "_extract_input", staticmethod(_spy))
    train, val = DataPipelineDirector(settings).build_dataloaders()
    assert isinstance(train.dataset, plane_queue.Queue)
    assert isinstance(train.dataset.subjects_dataset, LazyEncodeWrapper)
    for loader in (train, val):
        batch = next(iter(loader))
        assert batch["latent"].shape == batch["input"].shape
    assert seen and set(seen) == {plane.Subject}


class _StopError(Exception):
    """Raised by the planted ``create_datasets`` once it has seen its train index."""


def _spy_train_index(monkeypatch, shapes) -> list:
    """Overwrite each train record's ``shape`` with ``shapes`` as the build prepares it, and
    return the list the director's ``create_datasets`` call receives its train index in."""
    seen: list = []
    prepare = DataPipelineDirector._prepare_build

    def prepared(self, *args, **kwargs):
        build = prepare(self, *args, **kwargs)
        build.train_index = [dict(r, shape=list(sh)) for r, sh in zip(build.train_index, shapes, strict=True)]
        return build

    def create(_config, train_index, *_a, **_k):
        seen.append(train_index)
        raise _StopError

    monkeypatch.setattr(DataPipelineDirector, "_prepare_build", prepared)
    monkeypatch.setattr(DatasetInstantiator, "create_datasets", staticmethod(create))
    return seen


def test_the_patch_fit_filter_narrows_the_train_records_before_the_dataset_is_built(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    _install_seed_plan(monkeypatch, settings)
    seen = _spy_train_index(monkeypatch, [(S, C, 8, 8), (S, C, H, W)])
    with pytest.raises(_StopError):
        DataPipelineDirector(settings).build_dataloaders()
    assert [r["shape"] for r in seen[0]] == [[S, C, H, W]]


def test_a_patch_no_train_record_covers_raises_before_the_dataset_is_built(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    _install_seed_plan(monkeypatch, settings)
    seen = _spy_train_index(monkeypatch, [(S, C, 8, 8), (S, C, 8, 8)])
    with pytest.raises(ValueError, match="All 2 train subject"):
        DataPipelineDirector(settings).build_dataloaders()
    assert seen == []


def test_an_svd_arm_records_the_applied_compression_on_the_batch_and_in_provenance(
    tmp_path, monkeypatch
):
    from spectramr.data.batch_types import BatchAdapter
    from spectramr.infrastructure.training import snapshot_provenance as sp

    settings = _settings(tmp_path, coils={"processing_mode": "svd", "num_virtual_coils": 1})
    _install_seed_plan(monkeypatch, settings)
    train, val = DataPipelineDirector(settings).build_dataloaders()
    want = f"fit_key=input;physical_coils={C};identity=false"
    for loader in (train, val):
        raw = next(iter(loader))
        assert all(want in stamp for stamp in raw["coil_compression"])
        assert want in sp.coil_compression(BatchAdapter.from_dict(raw))
    record = sp.build_snapshot_provenance(settings, dataset=val.dataset, source="val")
    applied = [
        t["applied"]
        for t in record["applied"]["transforms"]
        if t["name"] == "SVDCoilCompressionOnInput"
    ]
    assert [a["applied"] for a in applied] == ["per_sample"]
