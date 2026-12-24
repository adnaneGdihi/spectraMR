"""``verified_calibration_split`` (SPEC-LIFECYCLE-001 U3, lane F D6, lane D rev2 section 3)."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.enums import SplitRole
from spectramr.data.splits.split_guard import SplitLeakError
from spectramr.infrastructure.builders.directors import test_split
from spectramr.infrastructure.builders.directors.test_split import (
    CALIBRATION_SPLIT_ROLE,
    DISJOINT_FROM,
    config_for_calibration_split,
    verified_calibration_split,
)
from spectramr.infrastructure.calibration.residual_calibration import calibration_pass_settings
from tests.utils.manifest_v1 import build_npy_manifest

SUBJECTS = {
    "index_path": "sub-01",
    "validation_index_path": "sub-02",
    "test_index_path": "sub-03",
}


def _manifest(tmp_path: Path, key: str, subject: str) -> str:
    """A crate-built v1 manifest holding one record of ``subject`` (``sub-NN``)."""
    return str(
        build_npy_manifest(tmp_path / key, subjects=1, per_subject=1, start=int(subject[-2:]))
    )


def _manifests(tmp_path: Path, calibration_subject: str = "sub-09") -> dict[str, str]:
    return {
        key: _manifest(tmp_path, key, subject)
        for key, subject in {**SUBJECTS, "calibration_index_path": calibration_subject}.items()
    }


def _namespace(paths: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        data=SimpleNamespace(dataset_type="d", source=SimpleNamespace(**paths))
    )


@pytest.fixture(scope="module")
def arm():
    from tests.fixtures.self_supervised_batches import load_arm

    return load_arm("ei_multicoil_m4raw_r4")


def _arm_on(arm, paths: dict[str, str]):
    source = arm.data.source.model_copy(update=paths)
    return arm.model_copy(update={"data": arm.data.model_copy(update={"source": source})})


# --- calibration_pass_settings delegates to verified_calibration_split (messages changed on purpose) ---


def test_the_pass_raises_on_a_calibration_subject_shared_with_train(tmp_path):
    with pytest.raises(SplitLeakError, match="sub-01"):
        calibration_pass_settings(_namespace(_manifests(tmp_path, "sub-01")))


def test_the_pass_raises_on_an_unverified_split(tmp_path):
    paths = {**_manifests(tmp_path), "test_index_path": str(tmp_path / "absent.json")}
    with pytest.raises(
        ValueError, match="cannot be verified"
    ):
        calibration_pass_settings(_namespace(paths))


def test_the_pass_raises_when_nothing_is_declared_to_compare(tmp_path):
    paths = {"calibration_index_path": _manifests(tmp_path)["calibration_index_path"]}
    with pytest.raises(
        ValueError, match="cannot be verified"
    ):
        calibration_pass_settings(_namespace(paths))


def test_the_calibration_copy_validates_on_the_calibration_manifest_uncapped(arm, tmp_path):
    paths = _manifests(tmp_path)
    copy = config_for_calibration_split(_arm_on(arm, paths))
    source = copy.data.source
    calibration = paths["calibration_index_path"]
    assert (source.index_path, source.validation_index_path) == (calibration, calibration)
    assert (source.test_index_path, source.calibration_index_path) == (None, None)
    loader = copy.validation.loader
    assert (loader.num_batches, loader.num_samples) == (None, None)


def test_the_calibration_copy_refuses_an_undeclared_manifest(arm):
    with pytest.raises(ValueError, match=re.escape("declare data.source.calibration_index_path")):
        config_for_calibration_split(_arm_on(arm, {"calibration_index_path": None}))


# --- declarations and placement (green) -----------------------------------------------------


def test_the_calibration_loader_is_built_under_the_evaluation_role():
    assert CALIBRATION_SPLIT_ROLE is SplitRole.EVALUATION


def test_the_manifests_compared_are_train_validation_and_test():
    assert DISJOINT_FROM == (
        ("index_path", "train"),
        ("validation_index_path", "validation"),
        ("test_index_path", "test"),
    )


# --- verified_calibration_split -----------------------------------------------------------


def test_a_calibration_manifest_sharing_one_subject_with_train_raises(arm, tmp_path):
    with pytest.raises(SplitLeakError, match="sub-01"):
        verified_calibration_split(_arm_on(arm, _manifests(tmp_path, "sub-01")))


def test_a_train_validation_leak_also_raises(arm, tmp_path):
    paths = _manifests(tmp_path)
    paths["validation_index_path"] = _manifest(tmp_path, "leaky_validation", "sub-01")
    with pytest.raises(SplitLeakError):
        verified_calibration_split(_arm_on(arm, paths))


@pytest.mark.parametrize(
    "unverifiable",
    ["calibration_absent", "test_absent", "nothing_to_compare", "calibration_undeclared"],
)
def test_a_split_that_cannot_be_verified_raises_and_is_never_skipped(arm, tmp_path, unverifiable):
    paths = _manifests(tmp_path)
    absent = str(tmp_path / "absent.json")
    if unverifiable == "calibration_absent":
        paths["calibration_index_path"] = absent
    elif unverifiable == "test_absent":
        paths["test_index_path"] = absent
    elif unverifiable == "nothing_to_compare":
        paths = {
            **dict.fromkeys(SUBJECTS),
            "calibration_index_path": paths["calibration_index_path"],
        }
    else:
        paths["calibration_index_path"] = None
    with pytest.raises(ValueError, match="cannot be verified") as caught:
        verified_calibration_split(_arm_on(arm, paths))
    assert not isinstance(caught.value, SplitLeakError)


def test_the_evaluation_copy_is_built_only_after_disjointness_was_checked(
    arm, tmp_path, monkeypatch
):
    """The copy sets index_path == validation_index_path on purpose; it is accepted because
    every declared manifest went through the guard first."""
    paths = _manifests(tmp_path)
    seen: list[dict] = []
    real_copy = test_split.config_for_calibration_split

    def spy_guard(splits, *, dataset):
        seen.append({name: [r["subject_id"] for r in recs] for name, recs in splits.items()})
        return {}

    def copy_after_guard(settings):
        assert seen, "the calibration copy was built before the disjointness check"
        return real_copy(settings)

    monkeypatch.setattr(test_split, "assert_disjoint_subjects", spy_guard)
    monkeypatch.setattr(test_split, "config_for_calibration_split", copy_after_guard)
    copy = verified_calibration_split(_arm_on(arm, paths))
    assert seen == [
        {
            "train": ["sub-01"],
            "validation": ["sub-02"],
            "test": ["sub-03"],
            "calibration": ["sub-09"],
        }
    ]
    source = copy.data.source
    assert source.index_path == source.validation_index_path == paths["calibration_index_path"]


def test_a_leak_stops_before_the_copy_is_built(arm, tmp_path, monkeypatch):
    built: list[object] = []
    monkeypatch.setattr(test_split, "config_for_calibration_split", built.append)
    with pytest.raises(SplitLeakError):
        verified_calibration_split(_arm_on(arm, _manifests(tmp_path, "sub-02")))
    assert built == []
