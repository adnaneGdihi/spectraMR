"""A chi record's geometry against the config, and the region its field map was measured in."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.data import QuantitativeConfigSchema
from spectramr.data.index.susceptibility_records import (
    check_susceptibility_geometry,
    check_whole_volume_patch,
    field_and_region,
)

_NAN = float("nan")
_CONFIG = QuantitativeConfigSchema(
    enabled=True,
    target_maps=["chi"],
    input_source="contrasts",
    voxel_size_mm=(1.0, 1.0, 2.0),
    field_direction=(0.0, 0.0, 1.0),
)
_RECORD = {"subject_id": "s", "voxel_size_mm": [1, 1, 2], "field_direction": [0, 0, 1]}


def test_a_record_of_the_stated_geometry_passes() -> None:
    check_susceptibility_geometry(_CONFIG, [_RECORD])


@pytest.mark.parametrize(
    "plant",
    [
        {"field_direction": [0, 1, 0]},
        {"voxel_size_mm": [2, 1, 1]},
        {"field_direction": None},
        {"voxel_size_mm": [1, 1]},
    ],
)
def test_planted_a_record_of_another_geometry(plant) -> None:
    with pytest.raises(ValueError, match=f"'s'.*{next(iter(plant))}"):
        check_susceptibility_geometry(_CONFIG, [_RECORD, {**_RECORD, **plant}])


def test_planted_a_patch_that_cuts_or_pads_a_volume() -> None:
    records = [{**_RECORD, "shape": [8, 9, 5]}]
    check_whole_volume_patch(_CONFIG, records, (8, 9, 5))
    for patch in ((8, 9, 1), (8, 9, 8)):
        with pytest.raises(ValueError, match="'s' has shape"):
            check_whole_volume_patch(_CONFIG, records, patch)
    with pytest.raises(ValueError, match="shape None"):
        check_whole_volume_patch(_CONFIG, [_RECORD], (8, 9, 5))


def test_the_nan_region_becomes_a_mask() -> None:
    field = torch.tensor([[1.0, _NAN], [float("inf"), 2.0]])
    filled, region = field_and_region(field, torch.zeros(2, 2), "s")
    assert filled.tolist() == [[1.0, 0.0], [0.0, 2.0]]
    assert region.tolist() == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize(
    ("field", "reference", "says"),
    [
        ([_NAN, _NAN], [0.0, 0.0], "field map has no"),
        ([1.0, _NAN], [_NAN, 1.0], "reference has no"),
    ],
)
def test_planted_a_volume_without_a_region_is_refused_by_name(field, reference, says) -> None:
    with pytest.raises(ValueError, match=f"'vol7'.*{says}"):
        field_and_region(torch.tensor(field), torch.tensor(reference), "vol7")
