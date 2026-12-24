"""A config-owned test partition is recorded once and re-derived identically afterwards."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from spectramr.data.index.test_split_record import (
    TEST_SPLIT_RECORD,
    derived_test_split_record,
    write_or_verify_test_split,
)
from spectramr.data.splits.split_provenance import PartitionStamp, SplitProvenance

pytestmark = pytest.mark.unit


def _data():
    return SimpleNamespace(
        split=SimpleNamespace(
            validation_fraction=0.1,
            holdout_subject=None,
            loso_fold=None,
            test_subjects=None,
        ),
        test_split=0.1,
        enable_test_split=True,
        source=SimpleNamespace(paired_manifest_path="m.json"),
    )


def _stamp(test=("s9", "s8"), route="config_owned", sha="abc", seed=7):
    partition = PartitionStamp(
        route=route,
        strategy="random",
        index=({"manifest_digest": sha},),
        records={"train": 1, "val": 1, "test": len(test)},
        subjects={"train": ["s1"], "val": ["s2"], "test": list(test)},
        seed=seed,
    )
    return SplitProvenance(partition=partition)


def test_record_names_the_recipe_and_the_subjects() -> None:
    rec = derived_test_split_record(_data(), _stamp())
    assert rec["strategy"] == "random" and rec["seed"] == 7
    assert rec["record_version"] == 2 and rec["order"].startswith("seeded subject-grouped shuffle")
    assert rec["test_fraction"] == 0.1 and rec["test_subjects"] == ["s8", "s9"]
    assert rec["manifest_digest"] == "abc"


@pytest.mark.parametrize(
    "stamp", [None, SplitProvenance(), _stamp(route="split_hint"), _stamp(test=())]
)
def test_no_record_without_a_config_owned_test_set(stamp) -> None:
    assert derived_test_split_record(_data(), stamp) is None


def test_first_run_writes_and_a_matching_rerun_passes(tmp_path) -> None:
    rec = derived_test_split_record(_data(), _stamp())
    write_or_verify_test_split(tmp_path, rec)
    assert json.loads((tmp_path / TEST_SPLIT_RECORD).read_text()) == rec
    write_or_verify_test_split(tmp_path, rec)


@pytest.mark.parametrize(
    "changed", [_stamp(test=("s9", "s7")), _stamp(sha="other")], ids=["subjects", "manifest"]
)
def test_planted_drift_in_the_test_set_raises(tmp_path, changed) -> None:
    write_or_verify_test_split(tmp_path, derived_test_split_record(_data(), _stamp()))
    with pytest.raises(ValueError, match="differs"):
        write_or_verify_test_split(tmp_path, derived_test_split_record(_data(), changed))


def test_an_inference_run_is_checked_against_the_training_record(tmp_path) -> None:
    write_or_verify_test_split(tmp_path, derived_test_split_record(_data(), _stamp()))
    inference = tmp_path / "inference"
    inference.mkdir()
    write_or_verify_test_split(inference, derived_test_split_record(_data(), _stamp()))
    with pytest.raises(ValueError, match="differs"):
        write_or_verify_test_split(
            inference, derived_test_split_record(_data(), _stamp(test=("s9", "s7")))
        )


def test_a_reverse_keyed_inference_run_is_checked_against_the_training_record(tmp_path) -> None:
    """``inference/reverse_<mode>/`` must not fall back to recording its own partition."""
    write_or_verify_test_split(tmp_path, derived_test_split_record(_data(), _stamp()))
    keyed = tmp_path / "inference" / "reverse_single_call_dc"
    keyed.mkdir(parents=True)
    with pytest.raises(ValueError, match="differs"):
        write_or_verify_test_split(
            keyed, derived_test_split_record(_data(), _stamp(test=("s9", "s7")))
        )


def test_an_inference_run_without_a_training_record_raises(tmp_path) -> None:
    inference = tmp_path / "inference"
    inference.mkdir()
    with pytest.raises(ValueError, match="recorded no test partition"):
        write_or_verify_test_split(inference, derived_test_split_record(_data(), _stamp()))


def _manifest(path, subjects):
    """A crate-written manifest v1: one ``.npy`` per listed subject entry."""
    import numpy as np
    import spectramr_io as io

    data = path.with_suffix("")
    for k, s in enumerate(subjects):
        (data / s).mkdir(parents=True, exist_ok=True)
        np.save(data / s / f"{s}_T1w_{k}.npy", np.zeros((2, 2), np.float32))
    io.manifest_build(str(data), "npy_slices", out=str(path))
    return path


def _named(manifest):
    data = _data()
    data.source = SimpleNamespace(paired_manifest_path=None, test_index_path=str(manifest))
    return data


def test_manifest_named_set_is_recorded(tmp_path) -> None:
    manifest = _manifest(tmp_path / "test.json", ["s2", "s1", "s1"])
    rec = derived_test_split_record(_named(manifest), None)
    assert rec["route"] == "manifest_named"
    assert rec["test_index_path"] == str(manifest)
    assert rec["test_subjects"] == ["s1", "s2"]
    assert rec["n_records"] == 3
    assert len(rec["test_records_sha256"]) == 64
    assert "manifest_digest" not in rec


def test_the_recorded_digest_keys_subject_and_relative_path(tmp_path) -> None:
    """The digest is of ``[subject, manifest-relative path]`` rows, so it is root-free."""
    import hashlib

    manifest = _manifest(tmp_path / "test.json", ["s2", "s1", "s1"])
    rec = derived_test_split_record(_named(manifest), None)
    rows = sorted([["s1", "s1/s1_T1w_1.npy"], ["s1", "s1/s1_T1w_2.npy"], ["s2", "s2/s2_T1w_0.npy"]])
    assert rec["test_records_sha256"] == hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def test_a_copy_with_another_data_root_verifies(tmp_path) -> None:
    """Two clusters hold copies under different roots; same records, same digest."""
    run = tmp_path / "run"
    run.mkdir()
    first = _manifest(tmp_path / "a" / "test.json", ["s1", "s2"])
    write_or_verify_test_split(run, derived_test_split_record(_named(first), None))
    second = _manifest(tmp_path / "b" / "test.json", ["s1", "s2"])
    record = derived_test_split_record(_named(second), None)
    write_or_verify_test_split(run, {**record, "test_index_path": str(first)})


def test_a_swapped_file_of_the_same_subject_is_refused(tmp_path) -> None:
    import shutil

    import spectramr_io as io

    run = tmp_path / "run"
    run.mkdir()
    first = _manifest(tmp_path / "a" / "test.json", ["s1"])  # s1/s1_T1w_0.npy
    write_or_verify_test_split(run, derived_test_split_record(_named(first), None))
    swapped = _manifest(tmp_path / "b" / "test.json", ["x", "s1"])  # s1/s1_T1w_1.npy
    shutil.rmtree(tmp_path / "b" / "test" / "x")
    io.manifest_build(str(tmp_path / "b" / "test"), "npy_slices", out=str(swapped))
    record = derived_test_split_record(_named(swapped), None)
    with pytest.raises(ValueError, match="differs"):
        write_or_verify_test_split(run, {**record, "test_index_path": str(first)})


def test_manifest_named_set_change_is_refused(tmp_path) -> None:
    manifest = _manifest(tmp_path / "test.json", ["s1", "s2"])
    run = tmp_path / "run"
    run.mkdir()
    write_or_verify_test_split(run, derived_test_split_record(_named(manifest), None))
    _manifest(manifest, ["s1", "s3"])
    with pytest.raises(ValueError, match="differs"):
        write_or_verify_test_split(run, derived_test_split_record(_named(manifest), None))


def test_a_missing_test_manifest_raises(tmp_path) -> None:
    with pytest.raises(ValueError, match="test_index_path"):
        derived_test_split_record(_named(tmp_path / "absent.json"), None)


def test_a_manifest_named_inference_run_predating_the_record_records_itself(tmp_path) -> None:
    manifest = _manifest(tmp_path / "test.json", ["s1"])
    inference = tmp_path / "run" / "inference"
    inference.mkdir(parents=True)
    write_or_verify_test_split(inference, derived_test_split_record(_named(manifest), None))
    assert (inference / TEST_SPLIT_RECORD).is_file()
    _manifest(manifest, ["s4"])
    with pytest.raises(ValueError, match="differs"):
        write_or_verify_test_split(inference, derived_test_split_record(_named(manifest), None))


def test_a_hint_test_side_of_a_pool_manifest_is_recorded() -> None:
    data = _data()
    data.source = SimpleNamespace(paired_manifest_path=None, index_path="pool.json")
    stamp = _stamp()
    stamp = SplitProvenance(
        partition=PartitionStamp(**{**stamp.partition.__dict__, "route": "manifest", "strategy": "manifest"})
    )
    rec = derived_test_split_record(data, stamp)
    assert rec["order"] == "the manifest's split_hint test side"
    assert rec["manifest_path"] == "pool.json" and rec["test_subjects"] == ["s8", "s9"]


def test_a_pool_manifest_split_by_another_strategy_has_no_carved_test_record() -> None:
    stamp = _stamp(route="manifest")
    stamp = SplitProvenance(
        partition=PartitionStamp(**{**stamp.partition.__dict__, "strategy": "loso"})
    )
    assert derived_test_split_record(_data(), stamp) is None


def test_a_seeded_carve_of_a_pool_manifest_records_its_seed() -> None:
    data = _data()
    data.source = SimpleNamespace(paired_manifest_path=None, index_path="pool.json")
    rec = derived_test_split_record(data, _stamp(route="manifest", seed=3))
    assert rec is not None and rec["seed"] == 3 and rec["order"].startswith("seeded")


def test_a_new_record_re_derives_equal(tmp_path) -> None:
    write_or_verify_test_split(tmp_path, derived_test_split_record(_data(), _stamp()))
    write_or_verify_test_split(tmp_path, derived_test_split_record(_data(), _stamp()))


def test_a_legacy_record_without_a_seed_still_verifies(tmp_path) -> None:
    """A record written before the seed was stamped has no ``record_version`` and ``seed: null``;
    it is verified on its subjects and digest, the legacy derivation, and is left as written."""
    new = derived_test_split_record(_data(), _stamp())
    assert new is not None
    legacy = {k: v for k, v in new.items() if k != "record_version"}
    legacy["seed"] = None
    (tmp_path / TEST_SPLIT_RECORD).write_text(json.dumps(legacy))
    write_or_verify_test_split(tmp_path, derived_test_split_record(_data(), _stamp()))
    assert json.loads((tmp_path / TEST_SPLIT_RECORD).read_text()) == legacy
    with pytest.raises(ValueError, match="test_subjects"):
        write_or_verify_test_split(
            tmp_path, derived_test_split_record(_data(), _stamp(test=("s9", "s7")))
        )


def test_a_versioned_record_with_another_seed_is_refused(tmp_path) -> None:
    write_or_verify_test_split(tmp_path, derived_test_split_record(_data(), _stamp(seed=7)))
    with pytest.raises(ValueError, match=r"recorded seed differs .*\(7 vs 8\)"):
        write_or_verify_test_split(tmp_path, derived_test_split_record(_data(), _stamp(seed=8)))


@pytest.mark.parametrize(
    ("route", "strategy", "recorded"),
    [
        ("config_owned", "random", True),
        ("config_owned", "loso_subject", True),
        ("config_owned", "subjects", True),
        ("config_owned", "auto", True),
        ("manifest", "manifest", True),
        ("manifest", "random", True),
        ("split_hint", "manifest", False),
        ("manifest_files", "manifest_files", False),
        ("directory", "random", False),
    ],
)
def test_a_carved_test_set_is_recorded_per_route_and_strategy(route, strategy, recorded) -> None:
    partition = PartitionStamp(**{**_stamp().partition.__dict__, "route": route, "strategy": strategy})
    rec = derived_test_split_record(_data(), SplitProvenance(partition=partition))
    assert (rec is not None) is recorded
