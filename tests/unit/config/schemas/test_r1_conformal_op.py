"""SPEC-LIFECYCLE-001 U2: the block of the ``r1_conformal`` operation names the knobs it reads."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.r1_conformal_op import R1ConformalOpConfig

pytestmark = pytest.mark.unit


def test_the_seed_is_required():
    with pytest.raises(ValidationError, match="seed"):
        R1ConformalOpConfig()


def test_an_unknown_knob_is_refused():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        R1ConformalOpConfig(seed=0, output_artefact="x.json")


@pytest.mark.parametrize(
    "bad",
    [
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"n_calibration": 9},
        {"foreground_threshold": 1.0},
        {"weight_part": "ema"},
    ],
)
def test_an_out_of_range_knob_is_refused(bad):
    with pytest.raises(ValidationError):
        R1ConformalOpConfig(seed=0, **bad)


def test_vf_residual_needs_its_basis():
    with pytest.raises(ValidationError, match="marker_basis_path"):
        R1ConformalOpConfig(seed=0, score_fn="vf_residual")
    assert R1ConformalOpConfig(seed=0, score_fn="vf_residual", marker_basis_path="m.pt")
