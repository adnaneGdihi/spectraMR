"""``load_quantitative_manifest``: a committed-generator manifest must fail loud when incomplete."""

from __future__ import annotations

import json

import pytest

from spectramr.data.index.quantitative_index import load_quantitative_manifest


def _good_records():
    return [
        {
            "subject_id": "Subj_00#0",
            "file_id": "Subj_00#0",
            "input_paths": ["/d/T1.nii.gz", "/d/T2.nii.gz", "/d/M0.nii.gz"],
            "map_paths": {"t1": "/d/T1.nii.gz", "t2": "/d/T2.nii.gz", "m0": "/d/M0.nii.gz"},
        }
    ]


def _write(tmp_path, obj):
    p = tmp_path / "nist_mrf_qmaps.json"
    p.write_text(json.dumps(obj))
    return p


def test_loads_valid_manifest(tmp_path):
    recs = load_quantitative_manifest(_write(tmp_path, _good_records()), ["t1", "t2", "m0"])
    assert len(recs) == 1
    assert recs[0]["map_paths"]["t1"].endswith("T1.nii.gz")


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        load_quantitative_manifest(tmp_path / "nope.json", ["t1"])


def test_non_list_manifest_raises(tmp_path):
    with pytest.raises(ValueError, match="must be a JSON list"):
        load_quantitative_manifest(_write(tmp_path, {"not": "a list"}), ["t1"])


def test_empty_input_paths_fails_loud(tmp_path):
    bad = _good_records()
    bad[0]["input_paths"] = []
    with pytest.raises(ValueError, match="empty 'input_paths'"):
        load_quantitative_manifest(_write(tmp_path, bad), ["t1"])


def test_missing_requested_map_fails_loud(tmp_path):
    rec = _good_records()
    rec[0]["map_paths"] = {"t1": "/d/T1.nii.gz", "t2": "/d/T2.nii.gz"}
    rec[0]["input_paths"] = ["/d/T1.nii.gz"]
    with pytest.raises(ValueError, match="missing requested map"):
        load_quantitative_manifest(_write(tmp_path, rec), ["t1", "t2", "m0"])
