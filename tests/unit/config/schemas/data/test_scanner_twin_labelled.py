"""``data.scanner_twin.labelled``: the class and its block, and what only a drawn body has."""

import pytest
from pydantic import ValidationError

from tests.unit.data.plane.datasets._twin_items import twin_config

BRAIN = "brain/labelled"
ROW = {
    "pattern": "/x/{subject}.nii.gz", "names": {0: "background", 1: "white_matter"}, "slice_mm": 5.0,
    "train": ["a"], "probe": ["b"], "heldout": ["c"],
}  # fmt: skip


def test_names_are_read_from_a_yaml_or_a_dump_of_it():
    row = twin_config(BRAIN, labelled=ROW | {"names": {"0": "background", "1": "csf"}}).labelled
    assert row.names == {0: "background", 1: "csf"}
    assert row.model_validate_json(row.model_dump_json()) == row


def test_values_go_by_the_names_of_the_library():
    row = ROW | {"values": {"white_matter": {"t1_ms": 800, "adc_mm2_s": 7e-4}}}
    values = twin_config(BRAIN, labelled=row).labelled.values
    assert values["white_matter"].given() == {"t1": 800, "adc": 7e-4}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pattern": "/x/a.nii"}, "lacks {subject}"),
        ({"probe": ["a"]}, "more than one patient set"),
        ({"slice_z_mm": [5, 0]}, "low <= high"),
        ({"values": {"csf": {}}}, "names has no"),
    ],
)
def test_what_the_block_refuses(change, message):
    with pytest.raises(ValidationError, match=message):
        twin_config(BRAIN, labelled=ROW | change)


@pytest.mark.parametrize(
    ("patients", "item", "over", "message"),
    [
        (BRAIN, "scan", {"labelled": None}, "is read by one class"),
        ("brain/healthy", "scan", {}, "is read by one class"),
        ("abdomen/labelled", "scan", {}, "/labelled"),
        (BRAIN, "course", {}, "scanner_twin.labelled"),
        (BRAIN, "volume", {"volume": {"partitions": 4, "slice_mm": 3.0}}, "that of the label volumes"),
        (BRAIN, "scan", {"physiology": {}}, "stands as it is"),
        (BRAIN, "scan", {"tissue_cv": 0.1}, "stands as it is"),
        (BRAIN, "scan", {"patient_options": {"age_years": [60, 60]}}, "stands as it is"),
        (BRAIN, "scan", {"magnetic_tissue": {"iron": {"putamen": [1, 2]}}}, "needs the nuclei"),
        (BRAIN, "scan", {"susceptibility": True, "patient_field": "tissue"}, "not parted"),
        (BRAIN, "scan", {"published_values": ["tissue"]}, "simulated patients"),
        (BRAIN, "scan", {"patients_draw": {"slice_z_mm": [0, 9]}}, "labelled"),
        (BRAIN, "scan", {"matrix": [32, 48]}, "labelled patients"),
        (BRAIN, "scan", {"scanner": {"draw": {"field_t": {"low": 2, "high": 3}}}}, "read the volume anew"),
        (BRAIN, "scan", {"inserted_lesions": {BRAIN: {"kind": "microbleed", "radius_mm": [2, 3],
                         "tissues": ["cortical_grey"]}}}, "labelled.names with that tissue"),
    ],
)  # fmt: skip
def test_what_does_not_go_with_it(patients, item, over, message):
    with pytest.raises(ValidationError, match=message):
        twin_config(patients, item, **{"labelled": ROW} | over)
