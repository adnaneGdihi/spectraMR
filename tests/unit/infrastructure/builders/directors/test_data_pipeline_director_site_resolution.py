"""A synthetic manifest through ``DataPipelineDirector``: the one site resolver on the real route.

``parse_fastmri_index`` reads a JSON manifest, ``ManifestLoader.load_fastmri_splits`` partitions
it leave-one-site-out through the crate's site leave-one-out and the director stamps
``split_provenance.site_resolution`` (SPEC-LIFECYCLE-001 D12). Only dataset construction and
the queue are replaced, so no H5 is decoded.
"""

import logging
import textwrap
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from spectramr.config.settings import TrainingSettings
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.index.manifest_v1 import write_v1
from spectramr.data.plane import director_build
from spectramr.data.splits.site_resolver import SITE_RESOLVER, SiteSplitError
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)

_PATTERN = r"(?P<site>hosp_[a-z])_sub\d+"


class _Indexed(TensorDataset):
    def __init__(self, records: list[dict]) -> None:
        super().__init__(torch.zeros(max(len(records), 1), 1, 8, 8))
        self.index = records

    def split_records(self) -> list[dict]:
        return list(self.index)


def _manifest(tmp_path, items: list[dict]) -> str:
    for item in items:
        (tmp_path / item["path"]).touch()
    return str(write_v1("manifest_from_files", tmp_path, "brain_fastmri", items, tmp_path / "manifest.json"))


def _settings(tmp_path, index_path: str, split: str) -> TrainingSettings:
    text = textwrap.dedent(f"""
        config_version: '1.0'
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: /tmp/logs}}, tensorboard_enabled: false}}
        data:
          dataset_type: kspace
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
          source: {{index_path: {index_path}}}
          split: {split}
        """)
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return TrainingSettings.from_yaml(str(path))


def _build(settings: TrainingSettings, **build_kwargs) -> DataPipelineDirector:
    def _datasets(_cfg, train_index, val_index, *_a, **_k):
        return _Indexed(train_index), _Indexed(val_index)

    def _train(_route, request, *, plan):
        return DataLoader(request.dataset, batch_size=1)

    with (
        patch.object(DatasetInstantiator, "create_datasets", staticmethod(_datasets)),
        patch.object(director_build, "build_plane_train_loader", _train),
    ):
        director = DataPipelineDirector(settings)
        director.build_dataloaders(num_workers=0, pin_memory=False, **build_kwargs)
    return director


def _item(name: str, subject: str, **site) -> dict:
    """A manifest v1 row: ``site`` is its one site column; a row without it names no site."""
    return {"path": f"{name}.h5", "subject_id": subject, "contrast": "T1", **site}


def test_loso_partitions_on_the_metadata_site_and_the_declared_file_name_rule(
    tmp_path, caplog
) -> None:
    items = [
        _item("a_sub01", "s1", site="Hosp_A"),
        _item("hosp_b_sub02", "s2"),  # named only by its file name
        _item("c_sub03", "s3", site="hosp_b"),
    ]
    split = f"{{type: loso, holdout_site: hosp_b, site_file_name_pattern: '{_PATTERN}'}}"
    settings = _settings(tmp_path, _manifest(tmp_path, items), split)
    with caplog.at_level(logging.INFO, logger="spectramr.data.splits.site_resolver"):
        director = _build(settings)
    served = director.served_records
    assert [r["file_id"] for r in served["train"]] == ["a_sub01"]
    assert [r["file_id"] for r in served["val"]] == ["hosp_b_sub02", "c_sub03"]
    assert director.split_provenance.site_resolution == {
        "resolver": SITE_RESOLVER,
        "source": "metadata.site",
        "file_name_pattern": _PATTERN,
        "num_records": 3,
        "num_records_from_file_name": 1,
    }
    assert "hosp_b_sub02" in caplog.text


def test_a_vendor_only_record_raises_naming_it_instead_of_becoming_a_site(tmp_path) -> None:
    items = [_item("a_sub01", "s1", site="hosp_a"), _item("b_sub02", "s2")]
    settings = _settings(tmp_path, _manifest(tmp_path, items), "{type: loso, holdout_site: ge}")
    with pytest.raises(SiteSplitError, match=r"(?s)b_sub02\.h5.*systemVendor is not a site"):
        _build(settings)


def test_no_site_consumer_stamps_nothing(tmp_path) -> None:
    items = [_item("a_sub01", "s1"), _item("b_sub02", "s2")]
    settings = _settings(tmp_path, _manifest(tmp_path, items), "{validation_fraction: 0.5}")
    assert _build(settings).split_provenance.site_resolution is None


def test_the_audit_replay_partitions_the_raw_manifest_as_the_loader_does(tmp_path) -> None:
    from spectramr.data.splits.split_leakage import analyze_split_leakage

    items = [_item(f"x_sub0{i}", f"s{i}", site=f"site_{i % 2}") for i in range(4)]
    settings = _settings(tmp_path, _manifest(tmp_path, items), "{type: loso, holdout_site: site_1}")
    served = _build(settings).served_records
    report = analyze_split_leakage(settings, split_seed=0)
    assert (report.status, report.mode) == ("clean", "manifest")
    assert (report.n_train, report.n_val) == (len(served["train"]), len(served["val"])) == (2, 2)
