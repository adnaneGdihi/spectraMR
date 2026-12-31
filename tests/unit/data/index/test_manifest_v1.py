"""Manifest v1 is the only manifest the loader reads; every other shape is refused by name."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

from spectramr.data.index.manifest_v1 import (
    WHOLE,
    ManifestAbsentError,
    ManifestRefusedError,
    load_v1,
    read_v1,
    records_from_columns,
    require_manifest,
    write_v1,
)
from tests.utils.manifest_v1 import build_npy_manifest, rewrite

pytestmark = pytest.mark.unit

KNOB = "data.source.index_path"
RANDOM = {"kind": "random", "val_fraction": 0.25, "test_fraction": 0.0, "group_by_identity": True}


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    return build_npy_manifest(tmp_path)


def test_a_v1_manifest_is_read_whole(manifest: Path) -> None:
    read = read_v1(manifest, knob=KNOB)
    assert len(read.records) == 8
    assert all(Path(r["primary_path"]).is_file() for r in read.records)
    assert {r["subject_id"] for r in read.records} == {f"sub-0{i}" for i in range(1, 5)}


def test_the_crate_splits_by_subject_and_stamps_its_provenance(manifest: Path) -> None:
    index = load_v1(manifest, knob=KNOB, strategy=RANDOM, seed=7, naming="release")
    train, val, test = index.sides()
    assert train and val and not test
    assert not {r["subject_id"] for r in train} & {r["subject_id"] for r in val}
    for key in ("source_path", "manifest_digest", "seed", "strategy", "crate_version"):
        assert key in index.provenance
    assert index.provenance["seed"] == 7


def test_the_naming_rule_and_the_absent_filter_are_stamped(manifest: Path) -> None:
    index = load_v1(manifest, knob=KNOB, strategy=RANDOM, seed=7, naming="release")
    assert index.provenance["naming"] == "release"
    assert "generated_filter" in index.provenance and index.provenance["generated_filter"] is None


def test_an_unknown_naming_rule_is_refused_naming_the_knob(manifest: Path) -> None:
    """Planted: a naming value outside the crate's list never degrades to the default."""
    with pytest.raises(ManifestRefusedError, match="naming") as info:
        load_v1(manifest, knob=KNOB, strategy=RANDOM, seed=7, naming="bogus")
    assert KNOB in str(info.value)


def test_the_m4raw_rule_refuses_a_name_that_names_no_patient(manifest: Path) -> None:
    """Planted: the fixture's ``sub-0N_*.npy`` names parse under the release rule, not m4raw."""
    load_v1(manifest, knob=KNOB, strategy=RANDOM, seed=7, naming="release")
    with pytest.raises(ManifestRefusedError, match=r"M4Raw|patient"):
        load_v1(manifest, knob=KNOB, strategy=RANDOM, seed=7, naming="m4raw")


def test_the_whole_strategy_puts_every_record_on_train(manifest: Path) -> None:
    index = load_v1(manifest, knob=KNOB, strategy=WHOLE, seed=0, naming="release")
    assert (len(index.train), index.val, index.test) == (8, [], [])


def test_one_seed_gives_one_split(manifest: Path) -> None:
    a = load_v1(manifest, knob=KNOB, strategy=RANDOM, seed=3, naming="release")
    b = load_v1(manifest, knob=KNOB, strategy=RANDOM, seed=3, naming="release")
    assert (a.train, a.val) == (b.train, b.val)


def test_columns_become_loader_records(tmp_path: Path) -> None:
    columns = {
        "id": ["a"],
        "path": ["s/a.h5"],
        "subject_id": ["s"],
        "site": ["X"],
        "coil_map_path": ["maps/a.pt"],
        "contrast": [None],
    }
    (rec,) = records_from_columns(columns, tmp_path)
    assert rec["primary_path"] == str(tmp_path / "s/a.h5")
    assert rec["sensitivity_path"] == str(tmp_path / "maps/a.pt")
    assert rec["metadata"] == {"site": "X"}
    assert rec["file_id"] == "a" and rec["manifest_id"] == "a"
    assert "contrast" not in rec


@pytest.mark.parametrize(
    ("path", "stem"),
    [("d/a.nii.gz", "a.nii"), ("d/.hidden", ".hidden"), ("d/name.", "name."), ("noext", "noext")],
)
def test_file_id_follows_the_pathlib_stem_rule(path: str, stem: str) -> None:
    (rec,) = records_from_columns({"path": [path]}, "/r/")
    assert (rec["file_id"], rec["primary_path"]) == (Path(path).stem, f"/r/{path}") == (stem, f"/r/{path}")


def test_a_column_shorter_than_path_is_refused() -> None:
    with pytest.raises(ValueError, match="'site' has 1 values for 2 records"):
        records_from_columns({"path": ["a.h5", "b.h5"], "site": ["X"]}, "/r")


def test_the_whole_strategy_is_the_strategy_tables_pre_split_of_no_indices() -> None:
    from spectramr.data.splits.strategy_table import pre_split_indices

    assert pre_split_indices([]) == WHOLE


# --- planted violations: one per refused shape, each naming the knob and the path ----------


def _refused(path: Path, match: str) -> None:
    for call in (
        lambda: read_v1(path, knob=KNOB),
        lambda: load_v1(path, knob=KNOB, strategy=RANDOM, seed=0, naming="release"),
    ):
        with pytest.raises(ManifestRefusedError, match=match) as info:
            call()
        assert KNOB in str(info.value) and path.name in str(info.value)


def test_an_older_manifest_version_is_refused(manifest: Path, tmp_path: Path) -> None:
    _refused(rewrite(manifest, tmp_path / "v3.json", manifest_version="3.0"), r'"3\.0"')


def test_a_manifest_without_a_version_is_refused(manifest: Path, tmp_path: Path) -> None:
    _refused(rewrite(manifest, tmp_path / "none.json", manifest_version=None), "absent")


def test_a_pickle_manifest_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "index.pkl"
    path.write_bytes(pickle.dumps([{"primary_path": "a.h5"}]))
    _refused(path, "pickle")


def test_a_missing_manifest_is_refused(tmp_path: Path) -> None:
    _refused(tmp_path / "absent.json", "does not exist")


def test_only_a_file_or_directory_absent_from_this_host_is_a_manifest_absent_error(
    manifest: Path, tmp_path: Path
) -> None:
    """The leakage audit skips on this subclass alone; every other refusal there is a failure."""
    with pytest.raises(ManifestAbsentError, match="does not exist"):
        load_v1(tmp_path / "absent.json", knob=KNOB, strategy=RANDOM, seed=0, naming="release")
    with pytest.raises(ManifestAbsentError, match="not a directory on this host"):
        load_v1(
            tmp_path / "no_tree", knob=KNOB, strategy=WHOLE, seed=0, naming="release",
            profile="npy_slices",
        )
    old = rewrite(manifest, tmp_path / "v3.json", manifest_version="3.0")
    with pytest.raises(ManifestRefusedError) as info:
        load_v1(old, knob=KNOB, strategy=RANDOM, seed=0, naming="release")
    assert not isinstance(info.value, ManifestAbsentError)


def test_a_missing_nex_manifest_names_the_filter_that_writes_it(tmp_path: Path) -> None:
    with pytest.raises(ManifestRefusedError) as info:
        require_manifest(tmp_path / "m4raw_data_slicechunked_nex3.json", knob=KNOB)
    assert "--profile m4raw_data_slicechunked --root <tree> --min-reps 3" in str(info.value)


def test_a_missing_plain_manifest_does_not_mention_the_filter(tmp_path: Path) -> None:
    with pytest.raises(ManifestRefusedError) as info:
        require_manifest(tmp_path / "m4raw_data_slicechunked.json", knob=KNOB)
    assert "--min-reps" not in str(info.value)


def test_an_unknown_top_level_key_is_refused(manifest: Path, tmp_path: Path) -> None:
    _refused(rewrite(manifest, tmp_path / "extra.json", bogus=1), 'unknown key "bogus"')


def test_an_unknown_record_key_is_refused(manifest: Path, tmp_path: Path) -> None:
    doc = json.loads(manifest.read_text())
    doc["records"][0]["weird"] = 1
    path = tmp_path / "record.json"
    path.write_text(json.dumps(doc))
    _refused(path, 'unknown key "weird"')


def test_a_manifest_edited_after_it_was_written_is_refused(manifest: Path, tmp_path: Path) -> None:
    doc = json.loads(manifest.read_text())
    doc["records"][0]["subject_id"] = doc["records"][2]["subject_id"]
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(doc))
    _refused(path, "edited after it was written")


def _files(root: Path, *names: str) -> None:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"x")


def test_a_file_list_is_written_by_the_crate_and_read_back(tmp_path: Path) -> None:
    _files(tmp_path, "a/s1.h5", "a/s2.h5")
    rows = [{"path": f"a/s{i}.h5", "subject_id": f"s{i}", "contrast": "T1"} for i in (1, 2)]
    out = write_v1("manifest_from_files", tmp_path, "brain_fastmri", rows, tmp_path / "m.json")
    read = read_v1(out, knob=KNOB)
    assert [r["primary_path"] for r in read.records] == [str(tmp_path / f"a/s{i}.h5") for i in (1, 2)]
    assert json.loads(out.read_text())["dataset"]["kind"] == "brain_fastmri"


def test_a_file_list_with_a_target_column_is_refused_by_the_crate(tmp_path: Path) -> None:
    _files(tmp_path, "s1.h5", "t1.h5")
    row = {"path": "s1.h5", "subject_id": "s1", "contrast": "T1", "target_path": "t1.h5"}
    with pytest.raises(ValueError):
        write_v1("manifest_from_files", tmp_path, "brain_fastmri", [row], tmp_path / "m.json")


def test_pairs_are_written_by_the_crate_and_a_reused_target_is_refused(tmp_path: Path) -> None:
    _files(tmp_path, "lq/a.nii.gz", "lq/b.nii.gz", "hq/a.nii.gz")
    pair = {
        "contrast": "synth_lq",
        "target_path": "hq/a.nii.gz",
        "target_contrast": "synth_hq",
        "pairing_status": "paired",
    }
    rows = [{"path": "lq/a.nii.gz", "subject_id": "a", **pair}]
    read = read_v1(write_v1("manifest_from_pairs", tmp_path, "flat_nifti", rows, tmp_path / "p.json"), knob=KNOB)
    assert read.records[0]["target_path"] == str(tmp_path / "hq/a.nii.gz")
    rows.append({"path": "lq/b.nii.gz", "subject_id": "b", **pair})
    with pytest.raises(ValueError):
        write_v1("manifest_from_pairs", tmp_path, "flat_nifti", rows, tmp_path / "q.json")


def _volumes(paths: list[str]) -> dict[str, list]:
    return {"id": [f"{p}#echo1" for p in paths], "path": paths, "volume": ["echo1"] * len(paths)}


def test_a_dicom_volume_is_named_after_its_manifest_id(tmp_path: Path) -> None:
    columns = _volumes(["a/T1", "b/T1"]) | {"target_volume": ["echo2", None]}
    first, second = records_from_columns(columns, tmp_path)
    assert (first["file_id"], second["file_id"]) == ("a_T1_echo1", "b_T1_echo1")
    assert (first["volume"], first["target_volume"]) == ("echo1", "echo2")
    assert "target_volume" not in second


def test_two_dicom_volumes_that_would_share_a_name_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="share the file id 'a_b_echo1'"):
        records_from_columns(_volumes(["a/b", "a b"]), tmp_path)
