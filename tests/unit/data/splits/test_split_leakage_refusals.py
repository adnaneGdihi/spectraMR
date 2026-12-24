"""Planted refusals: the leakage audit fails on every loader or crate refusal, with its reason.

A refusal the replay of ``ManifestLoader.load_index`` meets is the refusal the run meets at
build, so ``analyze_split_leakage`` reports it ``refused`` (the health check's ERROR), one test
per shape below. The held-out and calibration analyzers follow the same rule for a present
manifest the loader refuses. Only an inapplicable audit, or a manifest absent from this host, is
``skipped``, and each skip says why.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramr.data.index.manifest_v1 import ManifestRefusedError
from spectramr.data.splits.split_leakage import (
    analyze_calibration_split_leakage,
    analyze_split_leakage,
    analyze_test_split_leakage,
)
from spectramr.data.splits.split_leakage_core import SplitStatus, read_declared, read_present
from tests.unit.data.splits.test_split_leakage import _cfg, _named, _v1

pytestmark = pytest.mark.unit


def _refused(cfg, *reason: str) -> None:
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == SplitStatus.REFUSED and rep.mode == "loader", rep
    for text in reason:
        assert text in rep.detail, rep.detail


def _skipped(cfg, *reason: str) -> None:
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == SplitStatus.SKIPPED, rep
    for text in reason:
        assert text in rep.detail, rep.detail


# --- refusals: each one is a failure carrying the reason the loader or the crate gave ----------


def test_a_split_the_crate_cannot_form_is_refused(tmp_path: Path) -> None:
    path = _v1(tmp_path / "pool.json", ["sub-01"])
    cfg = _cfg(index_path=path, split_strategy="random", validation_split=0.5)
    _refused(cfg, "cannot form a non-overlapping train/val split", "pool.json")


def test_a_manifest_of_another_version_is_refused(tmp_path: Path) -> None:
    old = tmp_path / "v3.json"
    old.write_text('{"manifest_version": "3.0", "data_root": "", "records": []}')
    _refused(_cfg(index_path=str(old)), '"3.0"', "data.source.index_path")


def test_a_pickle_manifest_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "index.pkl"
    path.write_bytes(pickle.dumps([{"primary_path": "a.h5"}]))
    _refused(_cfg(index_path=str(path)), "pickle manifest")


def test_a_contrast_filter_that_empties_train_is_refused(tmp_path: Path) -> None:
    path = _v1(tmp_path / "pool.json", ["sub-01", "sub-02"])  # T1w files only
    _refused(_cfg(index_path=path, contrasts=["T2"]), "Train split is empty")


def test_site_knobs_under_a_manifest_split_are_refused(tmp_path: Path) -> None:
    path = _v1(tmp_path / "pool.json", ["sub-01", "sub-02"])
    cfg = _cfg(index_path=path, split_strategy="manifest", holdout_site="X")
    _refused(cfg, "are not applied under 'manifest'")


def test_an_unknown_dataset_type_is_refused(tmp_path: Path) -> None:
    path = _v1(tmp_path / "pool.json", ["sub-01", "sub-02"])
    _refused(_cfg(index_path=path, dataset_type="nonsense"), "'nonsense' is not recognised")


def test_a_pool_route_with_no_source_is_refused() -> None:
    _refused(_cfg(index_path=None), "declares no data.source.index_path")


def test_a_directory_with_a_profile_the_crate_does_not_know_is_refused(tmp_path: Path) -> None:
    cfg = _cfg(index_path=None)
    tree = SimpleNamespace(name="no_such_profile", path=str(tmp_path), split="both")
    object.__setattr__(cfg.data, "datasets", [tree])
    _refused(cfg, "no_such_profile")


# --- inapplicable: skipped, and the reason names why ------------------------------------------


def test_no_data_section_is_skipped() -> None:
    rep = analyze_split_leakage(SimpleNamespace(), split_seed=0)
    assert rep.status == SplitStatus.SKIPPED and rep.detail == "no data section."


def test_a_self_indexed_type_has_no_pool_and_is_skipped() -> None:
    _skipped(_cfg(index_path=None, dataset_type="synthetic"), "builds and splits its own records")


def test_the_image_folder_route_has_no_pool_and_is_skipped() -> None:
    _skipped(_cfg(index_path=None, dataset_type="image"), "route 'image_folder'")


def test_a_manifest_absent_from_this_host_is_skipped(tmp_path: Path) -> None:
    _skipped(_cfg(index_path=str(tmp_path / "gone.json")), "not on this host", "gone.json")


def test_a_scanned_directory_absent_from_this_host_is_skipped(tmp_path: Path) -> None:
    cfg = _cfg(index_path=None)
    tree = SimpleNamespace(name="npy_slices", path=str(tmp_path / "no_tree"), split="both")
    object.__setattr__(cfg.data, "datasets", [tree])
    _skipped(cfg, "not on this host", "no_tree")


# --- held-out test and calibration manifests: the same rule, one test per refusal shape --------


def _pickle(tmp_path: Path) -> tuple[str, str]:
    path = tmp_path / "refused.pkl"
    path.write_bytes(pickle.dumps([{"primary_path": "a.h5"}]))
    return str(path), "pickle manifest"


def _old_version(tmp_path: Path) -> tuple[str, str]:
    path = tmp_path / "refused.json"
    path.write_text('{"manifest_version": "3.0", "data_root": "", "records": []}')
    return str(path), '"3.0"'


def _not_json(tmp_path: Path) -> tuple[str, str]:
    path = tmp_path / "refused.json"
    path.write_text("not a manifest")
    return str(path), "is not a readable manifest v1"


def _unparsable_m4raw_name(tmp_path: Path) -> tuple[str, str]:
    """Readable v1, but the m4raw subject rule cannot name a patient for ``scan``."""
    return _named(tmp_path / "refused", "scan"), "'scan'"


_SHAPES = [_pickle, _old_version, _not_json, _unparsable_m4raw_name]
_POOL_KEYS = ("index_path", "validation_index_path")
_CALIBRATION_SIDES = ("index_path", "validation_index_path", "test_index_path")


def _sources(tmp_path: Path, keys: tuple[str, ...], override: dict[str, str]) -> SimpleNamespace:
    """An m4raw config whose ``keys`` each name a readable v1 manifest of one distinct patient."""
    paths = {key: _named(tmp_path / key, f"202206100{i}_T101") for i, key in enumerate(keys, 1)}
    paths.update(override)
    return SimpleNamespace(data=SimpleNamespace(dataset_type="m4raw", source=SimpleNamespace(**paths)))


def _held_out(tmp_path: Path, **override: str) -> SimpleNamespace:
    return _sources(tmp_path, ("test_index_path", *_POOL_KEYS), override)


def _calibration(tmp_path: Path, **override: str) -> SimpleNamespace:
    return _sources(tmp_path, ("calibration_index_path", *_CALIBRATION_SIDES), override)


@pytest.mark.parametrize("shape", _SHAPES, ids=lambda f: f.__name__.strip("_"))
def test_a_refused_held_out_test_manifest_is_refused(tmp_path: Path, shape) -> None:
    """Planted: before, a present test manifest the loader refuses was an info skip."""
    path, reason = shape(tmp_path)
    rep = analyze_test_split_leakage(_held_out(tmp_path, test_index_path=path))
    assert rep.status == SplitStatus.REFUSED and rep.mode == "held_out_test", rep
    assert reason in rep.detail and path in rep.detail, rep.detail


@pytest.mark.parametrize("key", _POOL_KEYS)
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda f: f.__name__.strip("_"))
def test_a_refused_pool_manifest_is_refused_by_the_held_out_audit(tmp_path: Path, shape, key) -> None:
    path, reason = shape(tmp_path)
    rep = analyze_test_split_leakage(_held_out(tmp_path, **{key: path}))
    assert rep.status == SplitStatus.REFUSED and rep.mode == "held_out_test", rep
    assert reason in rep.detail and path in rep.detail, rep.detail


@pytest.mark.parametrize("key", ("test_index_path", *_POOL_KEYS))
def test_a_manifest_absent_from_this_host_skips_the_held_out_audit(tmp_path: Path, key) -> None:
    gone = str(tmp_path / f"gone_{key}.json")
    rep = analyze_test_split_leakage(_held_out(tmp_path, **{key: gone}))
    assert rep.status == SplitStatus.SKIPPED, rep
    assert "not present locally" in rep.detail and "does not exist on this host" in rep.detail
    assert f"data.source.{key}" in rep.detail and gone in rep.detail


def test_present_valid_held_out_manifests_are_clean(tmp_path: Path) -> None:
    rep = analyze_test_split_leakage(_held_out(tmp_path))
    assert rep.status == SplitStatus.CLEAN and (rep.n_train, rep.n_val) == (2, 1), rep


@pytest.mark.parametrize("shape", _SHAPES, ids=lambda f: f.__name__.strip("_"))
def test_a_refused_calibration_manifest_is_refused(tmp_path: Path, shape) -> None:
    """Planted: before, a present calibration manifest the loader refuses was an info skip."""
    path, reason = shape(tmp_path)
    rep = analyze_calibration_split_leakage(_calibration(tmp_path, calibration_index_path=path))
    assert rep.status == SplitStatus.REFUSED and rep.mode == "calibration", rep
    assert reason in rep.detail and path in rep.detail, rep.detail


@pytest.mark.parametrize("key", _CALIBRATION_SIDES)
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda f: f.__name__.strip("_"))
def test_a_refused_scored_manifest_is_refused_by_the_calibration_audit(
    tmp_path: Path, shape, key
) -> None:
    path, reason = shape(tmp_path)
    rep = analyze_calibration_split_leakage(_calibration(tmp_path, **{key: path}))
    assert rep.status == SplitStatus.REFUSED and rep.mode == "calibration", rep
    assert reason in rep.detail and path in rep.detail, rep.detail


@pytest.mark.parametrize("key", ("calibration_index_path", *_CALIBRATION_SIDES))
def test_a_manifest_absent_from_this_host_skips_the_calibration_audit(tmp_path: Path, key) -> None:
    gone = str(tmp_path / f"gone_{key}.json")
    rep = analyze_calibration_split_leakage(_calibration(tmp_path, **{key: gone}))
    assert rep.status == SplitStatus.SKIPPED, rep
    assert "not present locally" in rep.detail and "does not exist on this host" in rep.detail
    assert f"data.source.{key}" in rep.detail and gone in rep.detail


def test_present_valid_calibration_manifests_are_clean(tmp_path: Path) -> None:
    rep = analyze_calibration_split_leakage(_calibration(tmp_path))
    assert rep.status == SplitStatus.CLEAN and "3 declared" in rep.detail, rep


# --- the tolerant reader keeps its semantics for its other caller (config_health/loader_workers) ---


@pytest.mark.parametrize("shape", [_pickle, _old_version, _not_json], ids=lambda f: f.__name__.strip("_"))
def test_read_declared_still_skips_a_refused_manifest_while_read_present_raises(
    tmp_path: Path, shape
) -> None:
    path, reason = shape(tmp_path)
    records, why = read_declared(path, "test_index_path")
    assert records is None and reason in why
    with pytest.raises(ManifestRefusedError, match=re.escape(reason)):
        read_present(path, "test_index_path")


def test_both_readers_skip_an_absent_manifest(tmp_path: Path) -> None:
    gone = str(tmp_path / "gone.json")
    for read in (read_declared, read_present):
        records, why = read(gone, "test_index_path")
        assert records is None and "does not exist on this host" in why
