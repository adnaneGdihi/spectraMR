"""A pass with a row per slice cuts volumes, but not the scans whose images are read together."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.data.batch_types import TrainingBatch
from spectramr.infrastructure.training.whole_items import images_as_rows, reads_whole_scans

ARMS = "experiments/inprogress/scanner_twin/scanner_twin_{}.yaml"


def _config(kwargs=None, scoring=None, metrics=None, dims=2):
    return SimpleNamespace(
        model=SimpleNamespace(model_type="classical_recon", spatial_dims=dims, model_kwargs=kwargs),
        validation=SimpleNamespace(scoring=SimpleNamespace(compute=scoring)),
        metrics=SimpleNamespace(compute=metrics),
    )


@pytest.mark.parametrize(
    ("config", "whole"),
    [
        (_config(), False),
        (_config({"joint_images": 8}), True),
        (_config({"joint_images": 8}, dims=3), False),
        (_config(scoring=["nmse", "saturation_asymmetry_error"]), True),
        (_config(metrics=["saturation_mt_ratio_error"]), True),
        (_config(scoring=["nmse"], metrics=["saturation_mt_ratio_error"]), False),
    ],
)
def test_who_reads_the_images_of_a_scan_together(config, whole) -> None:
    assert reads_whole_scans(config) is whole


@pytest.mark.parametrize(
    ("arm", "whole"),
    [("cest_unrolled", False), ("cest_unrolled_joint", True), ("cest_llr", True)],
)
def test_the_shipped_arms(arm, whole) -> None:
    assert reads_whole_scans(TrainingSettings.from_yaml(ARMS.format(arm))) is whole


def test_an_arm_of_another_dataset_keeps_a_row_per_slice() -> None:
    """The metrics block is always there: no settings are without the names the rule reads."""
    config = TrainingSettings.from_yaml(
        "experiments/inprogress/reconstruction/bicgstab_spirit_m4raw_r2.yaml"
    )
    assert isinstance(config.metrics.compute, list)
    assert reads_whole_scans(config) is False


def _volumes(b=2, images=3):
    x = torch.arange(b * images, dtype=torch.float32).reshape(b, images)[:, None, None, None]
    return x.expand(b, 4, 5, 6, images)


def test_the_images_of_an_item_are_adjacent_rows_with_its_fields() -> None:
    x = _volumes()
    batch = TrainingBatch(
        input=x, target=x + 10, mask=x[:, :1], coil_maps=x,
        metadata={"slice_index": torch.zeros(2), "te_ms": torch.tensor([1.0, 2.0]), "file_id": ["a", "b"], "note": "one", "n": 3},
    )  # fmt: skip
    (rows,) = images_as_rows([batch])
    assert rows.input[:, 0, 0, 0].tolist() == [0, 1, 2, 3, 4, 5]
    assert rows.target.shape == (6, 4, 5, 6) and rows.mask.shape == (6, 1, 5, 6)
    assert torch.equal(rows.coil_maps, rows.input)
    assert rows.metadata["te_ms"].tolist() == [1, 1, 1, 2, 2, 2]
    assert rows.metadata["file_id"] == ["a", "a", "a", "b", "b", "b"]
    assert (rows.metadata["note"], rows.metadata["n"]) == ("one", 3)
    for key in ("image_index", "slice_index"):
        assert rows.metadata[key].tolist() == [0, 1, 2, 0, 1, 2]
    assert batch.input.shape == (2, 4, 5, 6, 3)


def test_a_batch_of_slices_passes() -> None:
    batch = {"input": torch.zeros(2, 4, 5, 6)}
    assert next(images_as_rows([batch])) is batch
