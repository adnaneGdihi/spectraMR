"""``ManifestLoader.load_index`` builds a split once per process key and hands out copies."""

from __future__ import annotations

import json

import pytest

import spectramr.data.index.manifest_source as source_module
from spectramr.config.schemas.data.split_domain import DataSplitConfigSchema, FewShotConfigSchema
from spectramr.data.index.index_cache import CAPACITY, index_key
from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.splits.site_split_apply import SiteSplitSink
from tests.utils.data_config_stub import DataConfigStub
from tests.utils.manifest_v1 import build_npy_manifest

pytestmark = pytest.mark.unit
pytest.importorskip("spectramr_io")


@pytest.fixture
def reads(monkeypatch):
    calls: list[str] = []
    real = source_module.load_v1
    monkeypatch.setattr(
        source_module, "load_v1", lambda path, **kw: calls.append(str(path)) or real(path, **kw)
    )
    return calls


def _data(manifest, **split):
    split = {"type": "random", "validation_fraction": 0.25, **split}
    return DataConfigStub(
        dataset_type="kspace",
        index_path=str(manifest),
        validation_index_path=None,
        split=DataSplitConfigSchema(**split),
    )


def test_the_same_key_is_built_once(tmp_path, reads):
    data = _data(build_npy_manifest(tmp_path))
    a = ManifestLoader.load_index(data, 3)
    b = ManifestLoader.load_index(data, 3, SiteSplitSink())
    assert len(reads) == 1
    assert (a.train, a.val, a.partition) == (b.train, b.val, b.partition)


def test_another_seed_is_another_build(tmp_path, reads):
    data = _data(build_npy_manifest(tmp_path))
    ManifestLoader.load_index(data, 3)
    ManifestLoader.load_index(data, 4)
    assert len(reads) == 2


def test_an_edited_manifest_is_rebuilt(tmp_path, reads):
    manifest = build_npy_manifest(tmp_path)
    data = _data(manifest)
    ManifestLoader.load_index(data, 3)
    doc = json.loads(manifest.read_text())
    manifest.write_text(json.dumps(doc, indent=1))
    ManifestLoader.load_index(data, 3)
    assert len(reads) == 2


def test_a_caller_mutating_its_split_does_not_reach_the_next_caller(tmp_path):
    data = _data(build_npy_manifest(tmp_path))
    first = ManifestLoader.load_index(data, 3)
    clean = json.dumps([first.train, first.val, first.partition.to_json()], sort_keys=True)
    first.train[0]["subject_id"] = "planted"
    first.train[0].setdefault("metadata", {})["site"] = "planted"
    first.val.clear()
    first.partition.subjects["train"].append("planted")
    again = ManifestLoader.load_index(data, 3)
    assert json.dumps([again.train, again.val, again.partition.to_json()], sort_keys=True) == clean


def test_a_memoised_build_still_fills_the_callers_sink(tmp_path, reads):
    data = _data(build_npy_manifest(tmp_path), few_shot={"num_subjects": 2, "seed": 1})
    first, second = SiteSplitSink(), SiteSplitSink()
    ManifestLoader.load_index(data, 3, first)
    ManifestLoader.load_index(data, 3, second)
    assert len(reads) == 1
    assert second.few_shot == first.few_shot and second.few_shot["selected"]
    second.few_shot["selected"].append("planted")
    assert "planted" not in first.few_shot["selected"]


def test_a_derived_few_shot_seed_is_part_of_the_key(tmp_path, reads):
    data = _data(build_npy_manifest(tmp_path), few_shot={"num_subjects": 2})
    ManifestLoader.load_index(data, 3, SiteSplitSink(derived_few_shot_seed=1))
    ManifestLoader.load_index(data, 3, SiteSplitSink(derived_few_shot_seed=2))
    assert len(reads) == 2


def test_a_directory_scan_is_not_memoised():
    data = DataConfigStub(dataset_type="kspace", index_path=None, validation_index_path=None)
    assert index_key(data, 0, None, paired=False, two=False) is None


def test_the_memo_is_bounded_and_clears(tmp_path, reads):
    data = _data(build_npy_manifest(tmp_path))
    for seed in range(CAPACITY + 1):
        ManifestLoader.load_index(data, seed)
    assert len(ManifestLoader._memo) == CAPACITY
    ManifestLoader.load_index(data, 0)
    assert len(reads) == CAPACITY + 2
    ManifestLoader.clear_cache()
    assert len(ManifestLoader._memo) == 0


def test_the_derived_few_shot_seed_keys_only_a_draw_without_its_own(tmp_path):
    manifest = build_npy_manifest(tmp_path)
    plain = _data(manifest)
    assert index_key(plain, 3, 7, paired=False, two=False) == index_key(
        plain, 3, None, paired=False, two=False
    )
    unseeded = _data(manifest, few_shot=FewShotConfigSchema(num_subjects=1))
    assert index_key(unseeded, 3, 7, paired=False, two=False) != index_key(
        unseeded, 3, 8, paired=False, two=False
    )
