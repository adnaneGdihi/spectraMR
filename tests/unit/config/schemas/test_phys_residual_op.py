"""SPEC-LIFECYCLE-001 U2: the block of the ``phys_residual_conformal`` operation names the knobs it reads."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.phys_residual_op import PhysResidualConformalOpConfig

pytestmark = pytest.mark.unit

_BLOCK = {
    "tr_ms": 3000.0,
    "te_ms": 90.0,
    "default_b0": 0.3,
    "seed": 0,
}


@pytest.mark.parametrize("drop", ["seed", "default_b0", "tr_ms", "te_ms"])
def test_the_block_requires_the_knobs_the_operation_reads(drop):
    with pytest.raises(ValidationError, match=drop):
        PhysResidualConformalOpConfig(**{k: v for k, v in _BLOCK.items() if k != drop})


def test_an_unknown_key_or_weight_part_is_refused():
    with pytest.raises(ValidationError):
        PhysResidualConformalOpConfig(**_BLOCK, weight_part="ema")
    with pytest.raises(ValidationError):
        PhysResidualConformalOpConfig(**_BLOCK, output_artefact="x.json")
