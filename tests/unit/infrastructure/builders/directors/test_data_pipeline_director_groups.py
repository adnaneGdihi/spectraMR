"""The director stamps the run-level group vocabulary once (SPEC-LIFECYCLE-001 D12, ``data.groups``)."""

import textwrap
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from spectramr.config.schemas.data.groups import DataGroupsConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.plane import director_build
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.splits.group_tagging import tag_splits_with_groups, universal_sample_paths
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)


def _settings(tmp_path, groups: str = "") -> TrainingSettings:
    (tmp_path / "data").mkdir(exist_ok=True)
    text = (
        textwrap.dedent("""
        config_version: '1.0'
        model: {model_type: standard_unet, in_channels: 1, out_channels: 1}
        training: {training_mode: reconstruction, epochs: 1}
        optimization: {optimizer: {type: adam, learning_rate: 0.001}}
        logging: {sinks: {dir: /tmp/logs}, tensorboard_enabled: false}
        data:
          dataset_type: synthetic
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
        """)
        + groups
    )
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return TrainingSettings.from_yaml(str(path))


class _Indexed(TensorDataset):
    def __init__(self, records: list[dict]) -> None:
        super().__init__(torch.zeros(len(records), 1, 8, 8))
        self.index = records

    def split_records(self) -> list[dict]:
        return list(self.index)


def _build(settings: TrainingSettings, datasets) -> DataPipelineDirector:
    def _train(_route, request, *, plan):
        return DataLoader(request.dataset, batch_size=1)

    with (
        patch.object(
            DatasetInstantiator, "create_datasets", staticmethod(lambda *a, **k: datasets)
        ),
        patch.object(director_build, "build_plane_train_loader", _train),
    ):
        director = DataPipelineDirector(settings)
        director.build_dataloaders(num_workers=0, pin_memory=False)
    return director


_GROUPS = "  groups: {required_axes: [vendor, field], constants: {field: 0.064}}\n"


def test_the_default_stamps_nothing(tmp_path) -> None:
    director = _build(_settings(tmp_path), (_Indexed([]), _Indexed([])))
    assert director.group_vocabulary is None and director.split_provenance.groups is None


def test_declared_axes_stamp_the_vocabulary_the_route_tagged(tmp_path) -> None:
    settings = _settings(tmp_path, _GROUPS)
    tr = [{"primary_path": "/a.h5", "file_id": "a", "vendor": "ge"}, {"primary_path": "/b.h5", "file_id": "b", "vendor": "siemens"}]
    va = [{"primary_path": "/c.h5", "file_id": "c", "vendor": "ge"}]
    tagged = tag_splits_with_groups(
        settings.data.groups, _Indexed(tr), _Indexed(va), tr, va, universal_sample_paths
    )
    director = _build(settings, tagged)
    assert director.group_vocabulary is tagged[0].group_vocabulary
    stamp = director.split_provenance.groups
    assert stamp["required_axes"] == ["vendor", "field"] and stamp["num_groups"] == 2
    assert stamp["tuples"][0] == [0.064, "ge", None, None, None, None]


def test_declared_axes_on_a_route_that_does_not_tag_raise(tmp_path) -> None:
    with pytest.raises(ValueError, match="synthetic"):
        _build(_settings(tmp_path, _GROUPS), (_Indexed([]), _Indexed([])))


def test_the_parsed_block_is_the_schema(tmp_path) -> None:
    assert isinstance(_settings(tmp_path, _GROUPS).data.groups, DataGroupsConfigSchema)


def test_the_tagging_wrapper_forwards_split_records_to_the_split_guard(tmp_path) -> None:
    # Merge of the split guard (reads split_records) with group tagging (wraps the dataset).
    tr = [{"primary_path": "/a.h5", "file_id": "a", "vendor": "ge"}]
    va = [{"primary_path": "/c.h5", "file_id": "c", "vendor": "ge"}]
    wrapped = tag_splits_with_groups(
        _settings(tmp_path, _GROUPS).data.groups,
        _Indexed(tr),
        _Indexed(va),
        tr,
        va,
        universal_sample_paths,
    )
    assert wrapped[0].split_records() == tr


# --- data.sampling.group_balanced through the real k-space route (SPEC-LIFECYCLE-001 F7) -----

_SITES = {"A": 6, "B": 2, "C": 1}


def _kspace_settings(tmp_path, *, balanced: bool, sampler: str) -> TrainingSettings:
    """Tiny fastMRI-shaped files, three sites of unequal size, one validation file per site."""
    import numpy as np

    from spectramr.data.index.manifest_v1 import write_v1
    from tests.utils import h5_fixture as h5fx

    rng = np.random.default_rng(0)

    def write(name: str, site: str) -> dict:
        ks = rng.standard_normal((1, 2, 16, 16)) + 1j * rng.standard_normal((1, 2, 16, 16))
        with h5fx.File(tmp_path / name, "w") as f:
            f.create_dataset("kspace", data=ks.astype(np.complex64))
            f.create_dataset("reconstruction_rss", data=np.ones((1, 16, 16), np.float32))
        return {"path": name, "subject_id": name, "site": site, "contrast": "T1"}

    train = [write(f"tr_{s}{i}.h5", s) for s, n in _SITES.items() for i in range(n)]
    val = [write(f"va_{s}.h5", s) for s in _SITES]
    write_v1("manifest_from_files", tmp_path, "brain_fastmri", train, tmp_path / "train.json")
    write_v1("manifest_from_files", tmp_path, "brain_fastmri", val, tmp_path / "val.json")
    path = tmp_path / "config.yaml"
    path.write_text(
        textwrap.dedent(f"""
        config_version: '1.0'
        run: {{seed: 11}}
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: {tmp_path}/logs}}, tensorboard_enabled: false}}
        data:
          dataset_type: kspace
          source:
            root: {tmp_path}
            index_path: {tmp_path}/train.json
            validation_index_path: {tmp_path}/val.json
          sampling:
            patch_size: [16, 16, 1]
            group_balanced: {str(balanced).lower()}
          loader:
            batch_size: 3
          groups: {{required_axes: [site]}}
          modes: {{train: {{sampler: {{type: {sampler}}}}}}}
        """)
    )
    return TrainingSettings.from_yaml(str(path))


def test_the_whole_slice_route_tags_every_batch_with_its_group(tmp_path) -> None:
    director = DataPipelineDirector(_kspace_settings(tmp_path, balanced=False, sampler="full"))
    train_loader, _ = director.build_dataloaders(num_workers=0, pin_memory=False)
    assert train_loader.dataset.group_indices().tolist() == [0] * 6 + [1] * 2 + [2]
    assert director.split_provenance.group_sampler is None
    batch = next(iter(train_loader))
    assert batch["group_index"].dtype == torch.long and batch["group_index"].shape == (3,)


def test_the_patch_queue_route_refuses_the_knob(tmp_path) -> None:
    director = DataPipelineDirector(_kspace_settings(tmp_path, balanced=True, sampler="uniform"))
    with pytest.raises(PlaneRefused, match="group_balanced"):
        director.build_dataloaders(num_workers=0, pin_memory=False)
