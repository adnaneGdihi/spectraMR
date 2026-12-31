"""The block and the class of real heads, and what neither can say."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

BLOCK = {"pattern": "/heads/{subject}.nii.gz", "train": ["a"], "probe": ["b"], "heldout": ["c"]}


def config(head=BLOCK, patients=("brain/head",), **more):
    return ScannerTwinConfigSchema(patients=list(patients), head=head, **more)


def test_a_head_has_the_thickness_of_its_block():
    assert config(BLOCK | {"slice_mm": 4.0}).head.slice_mm == 4.0
    with pytest.raises(ValidationError, match="slice_mm is not read with head"):
        config(slice_mm={"brain": 5.0})


@pytest.mark.parametrize(
    "block,says",
    [
        ({"pattern": "/heads/a.nii.gz"}, "lacks {subject}"),
        ({"probe": ["a"]}, "more than one patient set"),
        ({"below_top_mm": [60, 30]}, "low <= high"),
        ({"fluid": 0.8}, "darker than grey"),
        ({"values": {"bone": {"pd": 0.1}}}, "'bone'"),
    ],
)
def test_a_block_that_cannot_be_read_is_refused(block, says):
    with pytest.raises(ValidationError, match=says):
        config(BLOCK | block)


@pytest.mark.parametrize(
    "given,says",
    [
        ({"head": None}, "needed by it"),
        ({"patients": ("brain/healthy",)}, "needed by it"),
        ({"susceptibility": True}, "not simulated with"),
        ({"tissue_cv": 0.05}, "tissue_cv"),
        ({"item": "stack", "neighbor_slices": 1}, "head"),
    ],
)
def test_what_a_split_volume_cannot_give_is_refused(given, says):
    with pytest.raises(ValidationError, match=says):
        config(**given)
