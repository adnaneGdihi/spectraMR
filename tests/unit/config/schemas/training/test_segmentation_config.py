from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from spectramr.config.schemas.training.segmentation import SegmentationConfig
from spectramr.config.schemas.validation import DownstreamSegmentationConfigSchema
from spectramr.config.settings import TrainingSettings

ARMS = Path("experiments/inprogress/scanner_twin")


def test_unknown_values_are_refused():
    assert SegmentationConfig().input_normalization == "zscore"
    for bad in ({"input_normalization": "minmax"}, {"threshold": 0.5}):
        with pytest.raises(ValidationError):
            SegmentationConfig.model_validate(bad)


def test_the_downstream_scorer_has_no_default_checkpoint():
    with pytest.raises(ValidationError, match="checkpoint"):
        DownstreamSegmentationConfigSchema.model_validate({})


def _arm(folder, name, change):
    row = yaml.safe_load((ARMS / f"scanner_twin_{name}.yaml").read_text())
    change(row)
    path = folder / "arm.yaml"
    path.write_text(yaml.safe_dump(row))
    return TrainingSettings.from_yaml(str(path))


STACK, SLICE = "heart_masks_stack", "heart_masks_healthy"
REFUSED = [
    (STACK, "absent_classes must be one of",
     lambda c: c["losses"]["image_losses"][1]["kwargs"].update(absent_classes="skip")),
    (STACK, "list cross_entropy too", lambda c: c["losses"]["image_losses"].pop(0)),
    (STACK, "model.out_channels must be 5", lambda c: c["model"].update(out_channels=4)),
    (STACK, "gives the network one image", lambda c: c["model"].update(in_channels=24)),
    (STACK, "fold_frames must be true", lambda c: c["training"]["segmentation"].pop("fold_frames")),
    (STACK, "is read by training.segmentation", lambda c: c["training"].pop("segmentation")),
    (STACK, "needs item: cine with cine.target: labels",
     lambda c: c["data"]["scanner_twin"]["cine"].update(target="frames", slices=1, slice_gap_mm=0.0)),
    (SLICE, "a score of the ejection_fraction needs",
     lambda c: c["metrics"].update(best_metric_name="val_ejection_fraction_error")),
    (SLICE, "a score of the fractional_area_change needs", lambda c: (
        c["metrics"].update(best_metric_name="val_fractional_area_change_error"),
        c["data"]["scanner_twin"]["cine"].update(serve="all"))),
]  # fmt: skip


@pytest.mark.parametrize(("name", "message", "change"), REFUSED)
def test_an_arm_that_cannot_train_or_score_is_refused_at_load(tmp_path, name, message, change):
    pytest.importorskip("spectramr_io.cine", reason="needs a spectramr_io with cines")
    _arm(tmp_path, name, lambda c: None)
    with pytest.raises(ValueError, match=message):
        _arm(tmp_path, name, change)


def test_a_segmentation_arm_without_losses_is_read(tmp_path):
    pytest.importorskip("spectramr_io.cine", reason="needs a spectramr_io with cines")
    assert _arm(tmp_path, SLICE, lambda c: c.pop("losses")).losses is None
