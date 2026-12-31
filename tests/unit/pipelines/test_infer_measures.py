"""``label_measures`` from the arm's YAML: the table ``infer`` writes beside a label map."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from spectramr.config.schemas.data.outputs import OutputChannelSchema
from spectramr.config.settings import TrainingSettings
from spectramr.pipelines.infer_director import run_infer_through_director
from spectramr.pipelines.infer_measures import write_label_measures
from tests.utils import nifti_fixture as nii

AFFINE = np.array([[1.5, 0, 0, -10], [0, 1.5, 0, 5], [0, 0, 3.0, 7], [0, 0, 0, 1.0]])
_ARM = """
config_version: '1.0'
workflow: {regime: mri_structural}
data:
  dataset_type: nifti_paired
  input_contrast: {name: T1w, normalization: none}
  target_contrast: {name: seg, normalization: none}
  processing: {normalization_type: as_stored}
  domain: {target_channels: 1}
  sampling: {patch_size: [32, 32, 1]}
  source: {paired_manifest_path: unused.json}
  modes:
    infer:
      input_sampling: acquired
      output:
        format: nifti
        multi_channel:
          enabled: true
          channels: [{name: labels, dtype: uint16, label_measures: true}]
model: {model_type: unet, in_channels: 1, out_channels: 3}
training:
  strategy_class: spectramr.infrastructure.training.strategies.segmentation_strategy.SegmentationStrategy
  device: cpu
  output_dir: OUT
  segmentation: {class_names: [background, liver, spleen]}
losses:
  image_losses: [{name: cross_entropy, weight: 1.0}]
  policy: {output_domain: image}
optimization:
  optimizer: {type: adamw, learning_rate: 0.0003}
  precision: {enabled: false}
logging:
  identity: {experiment: label_measures}
  sinks: {dir: OUT/logs}
"""


def _config(tmp_path) -> TrainingSettings:
    path = tmp_path / "arm.yaml"
    path.write_text(_ARM.replace("OUT", str(tmp_path / "run")))
    return TrainingSettings.from_yaml(path)


def test_infer_writes_the_volume_of_each_label_beside_the_map(tmp_path) -> None:
    labels = np.zeros((32, 32, 10), np.float32)
    labels[6:18, 6:20, 2:8] = 1
    labels[22:28, 22:28, 3:6] = 2
    nii.save(nii.Nifti1Image(labels * 100, AFFINE), tmp_path / "sub0_T1w.nii.gz")

    report = run_infer_through_director(
        config=_config(tmp_path),
        input_paths=[tmp_path / "sub0_T1w.nii.gz"],
        predict=lambda x, batch: x / 100,
        output_dir=tmp_path / "out",
        device="cpu",  # ty: ignore[invalid-argument-type]
    )

    (path,) = report["label_measures"]
    table = json.loads(Path(path).read_text())
    assert (tmp_path / "out" / table["file"]).is_file()
    assert "not clinical" in table["note"]
    liver, spleen = table["labels"]
    assert (liver["label"], liver["name"], spleen["name"]) == (1, "liver", "spleen")
    assert liver["volume_ml"] == pytest.approx(12 * 14 * 6 * 1.5 * 1.5 * 3 / 1000)
    assert spleen["voxels"] == 6 * 6 * 3
    # The box spans voxels 6..17, 6..19 and 2..7 of the input's own grid.
    assert liver["centroid_ras_mm"] == pytest.approx(
        [-10 + 11.5 * 1.5, 5 + 12.5 * 1.5, 7 + 4.5 * 3]
    )
    assert liver["extents_ras_mm"] == pytest.approx([18, 21, 18])


def test_a_map_without_an_affine_is_refused(tmp_path) -> None:
    volume = np.zeros((1, 8, 8, 8), np.float32)
    with pytest.raises(ValueError, match="a has no affine"):
        write_label_measures(
            _config(tmp_path),
            {"a": volume},
            {"a": [tmp_path / "a.h5"]},
            {},
            torch.device("cpu"),
            ".h5",
        )


def test_two_maps_whose_names_hold_a_dot_get_a_table_each(tmp_path) -> None:
    config = _config(tmp_path)
    channel = config.data.modes.infer.output.multi_channel.channels[0]  # ty: ignore[missing-union-attribute]
    multi = config.data.modes.infer.output.multi_channel.model_copy(  # ty: ignore[missing-union-attribute]
        update={"channels": [channel, channel]}
    )
    output = config.data.modes.infer.output.model_copy(update={"multi_channel": multi})  # ty: ignore[missing-union-attribute]
    infer = config.data.modes.infer.model_copy(update={"output": output})  # ty: ignore[missing-union-attribute]
    modes = config.data.modes.model_copy(update={"infer": infer})
    config = config.model_copy(update={"data": config.data.model_copy(update={"modes": modes})})
    files = [tmp_path / f"brain_0.3T_ch{c}.h5" for c in range(2)]
    volume = np.ones((2, 8, 8, 8), np.float32)
    written = write_label_measures(
        config, {"a": volume}, {"a": files}, {"a": AFFINE}, torch.device("cpu"), ".h5"
    )
    assert [p.name for p in written] == [f"brain_0.3T_ch{c}_measures.json" for c in range(2)]


@pytest.mark.parametrize("wrong", [{"dtype": "float32"}, {"scale": 2.0}, {"offset": 1.0}])
def test_label_measures_needs_whole_labels(wrong) -> None:
    with pytest.raises(ValidationError, match="whole-number labels"):
        OutputChannelSchema(
            **{"name": "labels", "dtype": "uint16", "label_measures": True, **wrong}  # ty: ignore[invalid-argument-type]
        )
