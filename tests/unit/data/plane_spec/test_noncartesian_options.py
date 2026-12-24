"""What the ``noncartesian_samples`` route refuses, from config alone."""

from __future__ import annotations

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.noncartesian_options import (
    ROUTE,
    noncartesian_defects,
    noncartesian_split,
)
from spectramr.data.precision import plan_for

ARM = "experiments/inprogress/reconstruction/gridding_sms_t1_radial.yaml"


def _data(changed: dict):
    """The shipped arm's data block with leaves replaced, by their dotted key."""
    data = TrainingSettings.from_yaml(ARM).data
    for key, value in changed.items():
        block, leaf = key.split(".")
        part = getattr(data, block).model_copy(update={leaf: value})
        data = data.model_copy(update={block: part})
    return data


@pytest.mark.parametrize(
    ("changed", "key"),
    [
        ({"processing.transforms": ["x"]}, None),
        ({"processing.enable_kspace_normalization": True}, None),
        ({"processing.enable_image_normalization": True}, "processing.normalization_type"),
        (
            {"processing.normalization_type": "percentile", "processing.normalization_kwargs": {"clamp": False}},
            "processing.normalization_type",
        ),
        ({"processing.enable_log_scaling": True}, None),
        ({"augmentation.enabled": True}, None),
        ({"source.validation_index_path": "v.json"}, None),
        ({"source.test_index_path": "t.json"}, None),
        ({"source.index_path": None}, None),
    ],
)  # fmt: skip
def test_planted_what_the_route_does_not_apply_is_refused(changed: dict, key: str | None) -> None:
    [(found, _)] = noncartesian_defects(_data(changed))
    assert found == "data." + (key or next(iter(changed)))


def test_the_shipped_arm_derives_the_served_family() -> None:
    data = TrainingSettings.from_yaml(ARM).data
    assert data.dataset_type == ROUTE and noncartesian_defects(data) == []
    kind, options = noncartesian_split(data, validation=True, precision=plan_for(data))
    assert kind == "preprocessed" and dict(options)["kspace_roles"] == []
