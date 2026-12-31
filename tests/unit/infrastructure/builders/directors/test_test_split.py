"""The held-out test loader is the validation pipeline over the test manifest, uncapped."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.enums import SplitRole
from spectramr.infrastructure.builders.directors.test_split import (
    config_for_calibration_split,
    config_for_test_split,
    declares_test_set,
)

ARM = "ei_multicoil_m4raw_r4"


@pytest.fixture(scope="module")
def arm():
    """The arm as committed: its test side is carved from one manifest's ``split_hint``."""
    from tests.fixtures.self_supervised_batches import load_arm

    return load_arm(ARM)


@pytest.fixture(scope="module")
def config(arm):
    """The arm with one manifest per split, so ``source.test_index_path`` names the test set."""
    source = arm.data.source.model_copy(
        update={
            "index_path": "train.json",
            "validation_index_path": "val.json",
            "test_index_path": "test.json",
        }
    )
    data = arm.data.model_copy(update={"source": source, "enable_test_split": False})
    return arm.model_copy(update={"data": data})


def test_arm_declares_its_test_set(arm, config):
    assert arm.data.enable_test_split
    assert declares_test_set(arm)
    assert declares_test_set(config)


def test_validation_split_becomes_the_test_manifest(config):
    swapped = config_for_test_split(config)
    source = swapped.data.source
    assert source.validation_index_path == config.data.source.test_index_path
    assert source.index_path == config.data.source.test_index_path
    assert source.test_index_path is None
    assert config.data.source.validation_index_path != config.data.source.test_index_path


def test_the_original_config_is_untouched(config):
    before = config.data.source.model_dump()
    config_for_test_split(config)
    assert config.data.source.model_dump() == before


def test_a_capped_validation_is_not_a_capped_test(config):
    capped_loader = config.validation.loader.model_copy(update={"num_batches": 3, "num_samples": 9})
    capped = config.model_copy(
        update={"validation": config.validation.model_copy(update={"loader": capped_loader})}
    )
    loader = config_for_test_split(capped).validation.loader
    assert (loader.num_batches, loader.num_samples) == (None, None)


def test_no_declared_test_set_raises_instead_of_borrowing_validation(config):
    source = config.data.source.model_copy(update={"test_index_path": None})
    bare = config.model_copy(update={"data": config.data.model_copy(update={"source": source})})
    assert not declares_test_set(bare)
    with pytest.raises(ValueError, match="No held-out test set"):
        config_for_test_split(bare)


def _with_calibration(config, path="calibration.json"):
    source = config.data.source.model_copy(update={"calibration_index_path": path})
    return config.model_copy(update={"data": config.data.model_copy(update={"source": source})})


def test_the_calibration_split_validates_on_the_calibration_manifest_uncapped(config):
    capped_loader = config.validation.loader.model_copy(update={"num_batches": 3, "num_samples": 9})
    capped = _with_calibration(config).model_copy(
        update={"validation": config.validation.model_copy(update={"loader": capped_loader})}
    )
    source = config_for_calibration_split(capped).data.source
    assert (source.index_path, source.validation_index_path) == ("calibration.json",) * 2
    assert (source.test_index_path, source.calibration_index_path) == (None, None)
    loader = config_for_calibration_split(capped).validation.loader
    assert (loader.num_batches, loader.num_samples) == (None, None)


def test_the_test_split_drops_the_calibration_manifest(config):
    assert config_for_test_split(_with_calibration(config)).data.source.calibration_index_path is None


def test_no_declared_calibration_set_raises_instead_of_borrowing_validation(config):
    from unittest.mock import MagicMock

    with pytest.raises(ValueError, match="No residual calibration set"):
        config_for_calibration_split(config)
    with pytest.raises(ValueError, match="No residual calibration set"):
        config_for_calibration_split(MagicMock())


def test_config_owned_paired_test_is_declared_only_when_the_partition_names_one():
    from types import SimpleNamespace

    from spectramr.config.schemas.data import DataSplitConfigSchema
    from spectramr.infrastructure.builders.directors.test_split import declares_test_set

    def cfg(**split):
        data = SimpleNamespace(
            source=SimpleNamespace(test_index_path=None, paired_manifest_path="m.json"),
            split=DataSplitConfigSchema(**split),
            enable_test_split=False,
        )
        return SimpleNamespace(data=data)

    assert declares_test_set(cfg(type="subjects", test_subjects=["07"]))
    assert not declares_test_set(cfg(type="subjects", val_subjects=["02"]))


def test_the_test_loader_scores_one_slice_per_batch(config, monkeypatch):
    from spectramr.infrastructure.builders.directors import data_pipeline_director, test_split

    seen, devices = {}, []

    class _Director:
        def __init__(self, cfg, device):
            devices.append(device)

        def build_dataloaders(self, **kw):
            seen.update(kw)
            return None, "loader"

    monkeypatch.setattr(data_pipeline_director, "DataPipelineDirector", _Director)
    assert test_split.build_test_loader(config, "cuda:0", num_workers=0) == "loader"
    assert devices == ["cuda:0"], "the test pass transforms on the run's device"
    # The test copy points both manifests at the test set: only the served side is guarded (I10).
    assert seen == {
        "num_workers": 0,
        "val_batch_size": test_split.TEST_BATCH_SIZE,
        "split_role": SplitRole.EVALUATION,
        "val_only": True,
    }


def test_a_hint_test_side_is_pinned_by_its_subjects(arm, tmp_path):
    """``split.type: manifest`` + ``enable_test_split``: the test pass is the hint's test side."""
    from tests.utils.manifest_v1 import build_m4raw_manifest

    files = [(split, f"20220610{i:02d}", "T1", 1) for i, split in enumerate(
        ("train", "train", "val", "test", "test"), start=1
    )]
    manifest = build_m4raw_manifest(tmp_path, files)
    # The arm itself declares `split.type: manifest` + `enable_test_split`; only the file differs.
    source = arm.data.source.model_copy(update={"index_path": str(manifest)})
    capped_loader = arm.validation.loader.model_copy(update={"num_batches": 3, "num_samples": 9})
    arm = arm.model_copy(
        update={
            "data": arm.data.model_copy(update={"source": source}),
            "validation": arm.validation.model_copy(update={"loader": capped_loader}),
        }
    )
    assert declares_test_set(arm)
    test_config = config_for_test_split(arm)
    loader = test_config.validation.loader
    assert (loader.num_batches, loader.num_samples) == (None, None)
    pinned = test_config.data
    assert pinned.split.type == "subjects"
    assert sorted(pinned.split.val_subjects) == ["2022061004", "2022061005"]
    assert pinned.enable_test_split is False
