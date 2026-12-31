"""Where a disease of an artery has a place, asked of the library's mean net at load."""

import copy

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

SAC = {
    "part": "aorta", "at_mm": 148, "direction": [0, -1, 0], "dome_mm": [28, 32], "neck_mm": [14, 16]
}  # fmt: skip
SEPARATION = {"part": "carotid_left.internal", "parent": "carotid_left.common"}


def _config(anatomy, physics, *, matrix=128, **block):
    row = {
        "item": "phase_contrast", "matrix": matrix, "fov_mm": {anatomy: 200.0},
        "patients": [f"{anatomy}/healthy"], "protocol_of": {anatomy: ["pc"]},
        "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4, "flip_deg": 15}},
        "scanners": {"a": {"snr0": {anatomy: 6.0}}},
        "phase_contrast": {
            "volume": {"partitions": 8, "slice_mm": 0.8}, "vessel_physics": {"branching": True} | physics,
        } | block,
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row))


@pytest.mark.parametrize(
    ("anatomy", "physics"),
    [
        ("brain", {"aneurysm": {"part": "basilar"}}),
        ("brain", {"aneurysm": {"part": "middle_left", "dome_mm": [5, 9], "neck_mm": [3, 4]}}),
        (
            "abdomen",
            {"aneurysm": SAC | {"vortex": 0.4}, "swirl": {"vessel": "vena_cava", "share": 0.2}},
        ),
        ("neck", {"separation": SEPARATION, "fork_mm": [-5, 5]}),
    ],
)
def test_a_disease_with_a_place_loads(anatomy, physics):
    assert _config(anatomy, physics).phase_contrast.vessel_physics.branching


@pytest.mark.parametrize(
    ("anatomy", "physics", "message"),
    [
        ("abdomen", {"branching": False, "aneurysm": SAC}, "state branching"),
        ("abdomen", {"aneurysm": SAC | {"part": "carotid"}}, "are not parts of the net"),
        ("abdomen", {"aneurysm": {"part": "aorta"}}, "are of a brain: state at_mm"),
        ("abdomen", {"aneurysm": SAC | {"at_mm": 5000}}, "aneurysm: "),
        (
            "abdomen",
            {"aneurysm": SAC | {"at_mm": 242}},
            "at_mm must be in",
        ),  # on the mean aorta alone
        ("abdomen", {"aneurysm": SAC | {"neck_mm": [0.5, 16]}}, "a neck of 0.5 mm needs cells"),
        (
            "brain",
            {"aneurysm": {"part": "basilar", "dome_mm": [1, 3]}},
            "a neck of 0.9 mm needs cells",
        ),
        ("neck", {"plaque": {}}, "state jet"),
        ("neck", {"separation": SEPARATION | {"parent": "carotid_right.common"}}, "does not leave"),
        ("neck", {"swirl": {"vessel": "carotid_left", "share": 0.2}}, "without branches"),
    ],
)
def test_a_disease_without_a_place_is_refused(anatomy, physics, message):
    with pytest.raises(ValidationError, match=message):
        _config(anatomy, physics)
