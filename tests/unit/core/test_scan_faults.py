"""The fault table is the simulator's own list, and a fault nobody named is unknown, not zero."""

import pytest
import torch

from spectramr.core.scan_faults import (
    FAULT_NAMES,
    FAULTS,
    encode_strength,
    fault_vectors,
)
from spectramr.data.plane.datasets._scanner_twin_faults import _OF_SCAN, _OF_SCENE


def test_every_fault_has_a_scale_and_a_strength():
    assert set(_OF_SCENE) | set(_OF_SCAN) == set(FAULTS) and not set(_OF_SCENE) & set(_OF_SCAN)
    assert all(row.scale > 0 for row in FAULTS.values())


def test_a_missing_fault_is_unknown_and_an_unknown_name_is_refused():
    strength, known = fault_vectors({"b0": 30.0, "noise": 0.0}, torch.device("cpu"))
    assert known.sum() == 2 and known[FAULT_NAMES.index("noise")] == 1
    assert strength[FAULT_NAMES.index("b0")] == 30.0
    assert known[FAULT_NAMES.index("motion")] == 0
    with pytest.raises(ValueError, match="b2"):
        fault_vectors({"b2": 1.0}, torch.device("cpu"))


def test_a_strength_is_coded_in_units_of_its_scale():
    scales = torch.tensor([row.scale for row in FAULTS.values()])
    small, large = encode_strength(scales * 1e-3), encode_strength(scales * 1e3)
    torch.testing.assert_close(small, torch.full_like(small, 1e-3))
    assert (large > 7).all() and (large < 8).all()
