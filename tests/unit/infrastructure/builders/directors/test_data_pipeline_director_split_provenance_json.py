"""Characterization: the ``data_split`` JSON of ``provenance.json``, route by route.

Each route is built through ``DataPipelineDirector`` (dataset construction and the queue
replaced, no model) and serialised the way ``outputs.py`` writes ``provenance.json``. The text
must match the golden file key for key and in order. Regenerate the golden only for an
intended change: ``SPLIT_PROVENANCE_GOLDEN_WRITE=1 pytest <this file>``.
"""

from __future__ import annotations

import json
import os
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from spectramr.config.settings import TrainingSettings
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.plane import director_build
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)
from spectramr.infrastructure.logging.provenance import data_split_provenance
from tests.utils.manifest_v1 import (
    build_npy_manifest,
    build_ulf_manifest,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _leave_this_process_reader_cache_alone(monkeypatch):
    from spectramr.data.readers import read_cache

    monkeypatch.setattr(read_cache, "configure_reader_cache", lambda *_a, **_k: None)


_GOLDEN = Path(__file__).with_name("split_provenance_golden.json")
_WRITE = os.environ.get("SPLIT_PROVENANCE_GOLDEN_WRITE") == "1"
_HEAD = """
config_version: '1.0'
run: {seed: 11}
model: {model_type: standard_unet, in_channels: 1, out_channels: 1}
training: {training_mode: reconstruction, epochs: 1}
optimization: {optimizer: {type: adam, learning_rate: 0.001}}
logging: {sinks: {dir: /tmp/logs}}
"""


class _Indexed(TensorDataset):
    def __init__(self, records: list[dict]) -> None:
        super().__init__(torch.zeros(max(len(records), 1), 1, 8, 8))
        self.index = records

    def split_records(self) -> list[dict]:
        return list(self.index)


def _settings(tmp_path: Path, data: str) -> TrainingSettings:
    path = tmp_path / "config.yaml"
    path.write_text(_HEAD + "data:\n" + textwrap.indent(textwrap.dedent(data), "  "))
    return TrainingSettings.from_yaml(str(path))


def _build(settings: TrainingSettings, datasets=None, **kwargs) -> DataPipelineDirector:
    def _datasets(_cfg, train_index, val_index, *_a, **_k):
        return datasets or (_Indexed(train_index), _Indexed(val_index))

    def _train(_route, request, *, plan):
        return DataLoader(request.dataset, batch_size=1)

    with (
        patch.object(DatasetInstantiator, "create_datasets", staticmethod(_datasets)),
        patch.object(director_build, "build_plane_train_loader", _train),
    ):
        director = DataPipelineDirector(settings)
        director.build_dataloaders(num_workers=0, pin_memory=False, **kwargs)
    return director


def _text(director: DataPipelineDirector, tmp_path: Path) -> str:
    stamp = data_split_provenance(SimpleNamespace(data_split=director.split_provenance))
    assert stamp is not None
    stamp.pop("plane", None)  # a path-dependent spec digest and host facts
    text = json.dumps(stamp, indent=2, default=str).replace(str(tmp_path), "<tmp>")
    # The crate's digests of a manifest hold its scan time, file mtimes and tmp paths.
    text = re.sub(r'("(?:manifest|records)_digest": )"[0-9a-f]+"', r'\1"<digest>"', text)
    text = re.sub(r'("crate_version": )"[^"]+"', r'\1"<version>"', text)
    return text


def _synthetic_unapplied(tmp_path: Path) -> DataPipelineDirector:
    data = "dataset_type: synthetic\nsampling: {patch_size: [32, 32, 1]}\nloader: {batch_size: 2}\n"
    return _build(_settings(tmp_path, data + "caching: {strategy: ram}\n"), (_Indexed([]),) * 2)


def _kspace_sites_few_shot(tmp_path: Path) -> DataPipelineDirector:
    """Ten subjects at three sites; the site is the contrast token of the file name."""
    start = 1
    for contrast, subjects in (
        ("hospa", 6),
        ("Hospb", 1),
        ("hospb", 1),
        ("hospc", 1),
        ("HOSPC", 1),
    ):
        manifest = build_npy_manifest(
            tmp_path, subjects=subjects, per_subject=1, contrast=contrast, start=start
        )
        start += subjects
    data = f"""\
        dataset_type: kspace
        sampling:
          patch_size: [32, 32, 1]
        loader:
          batch_size: 2
        source: {{index_path: {manifest}}}
        split: {{type: loso, holdout_site: hospb, test_sites: [Hospc],
                 site_file_name_pattern: '(?i)sub-\\d+_(?P<site>hosp[abc])_\\d+',
                 few_shot: {{num_subjects: 2, seed: 3}}}}
        """
    return _build(_settings(tmp_path, data))


def _paired(tmp_path: Path, split: str) -> DataPipelineDirector:
    """Six subjects of a crate-built ULF paired tree (``sub-01`` .. ``sub-06``), one T1w pair each."""
    manifest = build_ulf_manifest(tmp_path, [f"{i:02d}" for i in range(1, 7)])
    data = f"""\
        dataset_type: nifti_paired
        sampling: {{patch_size: [32, 32, 1]}}
        loader: {{batch_size: 2}}
        source: {{paired_manifest_path: {manifest}}}
        modes: {{train: {{sampler: {{type: full}}}}}}
        split: {split}
        """
    return _build(_settings(tmp_path, data))


def _paired_config_owned(tmp_path: Path) -> DataPipelineDirector:
    split = "{type: subjects, val_subjects: [sub-05], test_subjects: [sub-06]}"
    return _paired(tmp_path, split)


def _paired_config_owned_few_shot(tmp_path: Path) -> DataPipelineDirector:
    split = "{type: subjects, val_subjects: [sub-05], test_subjects: [sub-06],"
    return _paired(tmp_path, split + " few_shot: {num_subjects: 2, seed: 3}}")


def _multi_domain(tmp_path: Path, per_domain_validation: bool, parent=None) -> DataPipelineDirector:
    from spectramr.data.builders import multi_domain_loaders
    from tests.unit.infrastructure.builders.directors.test_data_pipeline_director_split_guard import (
        _DOMAIN_RECORDS,
        _fake_domain_build,
        _multi_domain_config,
    )

    with (
        patch.dict(_DOMAIN_RECORDS, {"/v/b": [{"subject_id": "b2", "file_id": "b2f"}]}),
        patch.object(DataPipelineDirector, "build_dataloaders", _fake_domain_build),
        patch.object(multi_domain_loaders, "build_balancer", lambda **_k: "balancer"),
    ):
        director = DataPipelineDirector(_multi_domain_config())
        director.build_multi_domain_dataloaders()
        if per_domain_validation:
            director.build_multi_domain_val_loader()
    if not per_domain_validation:
        # The parent's own val build after the domains (data_builder's shared-val branch).
        parent = parent or _build(
            _settings(tmp_path, "dataset_type: synthetic\nloader: {batch_size: 2}\n")
        )
        director._config = parent._config
        with (
            patch.object(
                DatasetInstantiator,
                "create_datasets",
                staticmethod(lambda _c, tr, va, *_a, **_k: (_Indexed(tr), _Indexed(va))),
            ),
        ):
            director.build_dataloaders(num_workers=0, pin_memory=False, val_only=True)
    return director


_ROUTES = {
    "synthetic_unapplied": _synthetic_unapplied,
    "kspace_sites_few_shot": _kspace_sites_few_shot,
    "paired_config_owned": _paired_config_owned,
    "multi_domain_shared_val": lambda p: _multi_domain(p, per_domain_validation=False),
    "multi_domain_shared_val_paired_parent": lambda p: _multi_domain(
        p, per_domain_validation=False, parent=_paired_config_owned(p)
    ),
    "paired_config_owned_few_shot": _paired_config_owned_few_shot,
    "multi_domain_per_domain_val": lambda p: _multi_domain(p, per_domain_validation=True),
}


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_the_data_split_json_is_unchanged(tmp_path, monkeypatch, route: str) -> None:
    monkeypatch.chdir(tmp_path)
    text = _text(_ROUTES[route](tmp_path), tmp_path)
    golden = json.loads(_GOLDEN.read_text()) if _GOLDEN.is_file() else {}
    if _WRITE:
        golden[route] = text
        _GOLDEN.write_text(json.dumps(golden, indent=2, sort_keys=True) + "\n")
    assert text == golden[route]


def test_a_config_owned_partition_survives_the_dataset_route_stamp(tmp_path, monkeypatch) -> None:
    """Regression: the partition's ``route`` and the director's dataset route shared one root key."""
    from spectramr.data.index.test_split_record import derived_test_split_record

    monkeypatch.chdir(tmp_path)
    director = _paired_config_owned(tmp_path)
    record = director.split_provenance
    assert record.partition.route == "config_owned"
    assert record.dataset_route["name"] == "nifti_paired"
    derived = derived_test_split_record(director._config.data, record)
    assert derived is not None and derived["test_subjects"] == ["sub-06"]
