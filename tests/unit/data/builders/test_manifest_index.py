"""``build_index_from_manifest``: the bart/ismrmrd/twix/oracle index from a manifest v1.

When an arm sets ``data.source.index_path`` these loaders build their native index from the
manifest's records instead of globbing the disk, so ``index_path`` is a read knob for every
dataset family. The manifest is the crate's (``spectramr_io.manifest_build``); only the shape of
the index is tested here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.data.builders.manifest_index import build_index_from_manifest
from spectramr.data.index.manifest_v1 import ManifestRefusedError
from tests.utils.manifest_v1 import build_npy_manifest

pytestmark = pytest.mark.unit


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    return build_npy_manifest(tmp_path, subjects=2, per_subject=2)


def _files(tmp_path: Path) -> list[str]:
    return sorted(str(p) for p in (tmp_path / "data").rglob("*.npy"))


@pytest.mark.parametrize("file_type", ["bart", "ismrmrd", "twix"])
def test_the_index_is_every_record_path_under_the_manifest_root(manifest, tmp_path, file_type):
    assert sorted(build_index_from_manifest(manifest, file_type)) == _files(tmp_path)


def test_file_pattern_keeps_the_matching_stems(manifest):
    index = build_index_from_manifest(manifest, "bart", file_pattern="sub-02")
    assert len(index) == 2 and all("sub-02" in Path(p).stem for p in index)


def test_oracle_index_pairs_each_stack_with_the_shared_b0_map(manifest, tmp_path):
    index = build_index_from_manifest(manifest, "oracle_bssfp", oracle_b0_map="maps/b0.nii")
    assert len(index) == 4
    assert {e["b0_map"] for e in index} == {str(tmp_path / "data" / "maps" / "b0.nii")}
    assert sorted(e["stack"] for e in index) == _files(tmp_path)


def test_oracle_without_its_b0_map_raises(manifest):
    with pytest.raises(ValueError, match="b0_map"):
        build_index_from_manifest(manifest, "oracle_bssfp")


def test_an_unsupported_file_type_raises(manifest):
    with pytest.raises(ValueError, match="unsupported file_type 'nifti'"):
        build_index_from_manifest(manifest, "nifti")


def test_an_old_manifest_is_refused_naming_the_knob(tmp_path):
    old = tmp_path / "demo.json"
    old.write_text('{"manifest_version": "3.0", "data_root": "", "records": []}')
    with pytest.raises(ManifestRefusedError, match=r"data\.source\.index_path.*demo\.json"):
        build_index_from_manifest(old, "bart")
