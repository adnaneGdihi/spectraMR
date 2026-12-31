"""Planted: ``joint_images`` that would join images of different scans is refused at load."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from tests.unit.data.plane.datasets._quantity_items import quantity_row

ARMS = Path("experiments/inprogress/scanner_twin")


def _load(tmp_path: Path, arm: str, change) -> TrainingSettings:
    declared = yaml.safe_load((ARMS / f"{arm}.yaml").read_text())
    change(declared)
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(declared))
    return TrainingSettings.from_yaml(str(path))


@pytest.mark.parametrize("arm", ["scanner_twin_cest_unrolled_joint", "scanner_twin_cest_llr"])
def test_the_count_must_be_the_images_of_the_scan(tmp_path, arm):
    assert _load(tmp_path, arm, lambda d: None).model.model_kwargs["joint_images"] == 8
    with pytest.raises(ValueError, match="joint_images: 4 is not the 8 images"):
        _load(tmp_path, arm, lambda d: d["model"]["model_kwargs"].update(joint_images=4))


def test_a_scan_without_a_series_has_nothing_to_join(tmp_path):
    with pytest.raises(ValueError, match="joins the images of one scan"):
        _load(
            tmp_path,
            "scanner_twin_unrolled_uniform",
            lambda d: d["model"]["model_kwargs"].update(joint_images=8),
        )


def _of_carbon(declared):
    """The arm with the 24 images of a carbon scan in the place of its offsets."""
    twin = declared["data"]["scanner_twin"]
    row = quantity_row("carbon", block={"target": "series"}, scanner={"n_coils": 4})
    keep = {k: twin[k] for k in ("epoch_items", "train_patients") if k in twin}
    declared["data"]["scanner_twin"] = row | keep
    declared["model"]["model_kwargs"]["joint_images"] = 24


def test_the_images_of_a_quantity_scan_are_counted_as_those_of_an_offset_series(tmp_path):
    pytest.importorskip("spectramr_io.hyperpolarised_carbon")
    arm = "scanner_twin_cest_unrolled_joint"
    assert _load(tmp_path, arm, _of_carbon).data.scanner_twin.item == "quantity"

    def wrong(declared):
        _of_carbon(declared)
        declared["model"]["model_kwargs"]["joint_images"] = 8

    with pytest.raises(ValueError, match=r"joint_images: 8 is not the 24 images"):
        _load(tmp_path, arm, wrong)
