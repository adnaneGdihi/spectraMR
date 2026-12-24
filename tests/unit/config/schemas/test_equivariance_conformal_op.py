"""SPEC-LIFECYCLE-001 U2: the block of the ``equivariance_conformal`` operation names the knobs it reads."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.equivariance_conformal_op import EquivarianceConformalOpConfig

pytestmark = pytest.mark.unit


def test_the_block_requires_a_seed():
    with pytest.raises(ValidationError, match="seed"):
        EquivarianceConformalOpConfig()


@pytest.mark.parametrize(
    "bad",
    [
        {"weight_part": "ema"},
        {"output_artefact": "x.json"},
        {"group": "SO3"},
        {"exchangeability_split": "cross"},
        {"exchangeability_test": "chi2"},
    ],
)
def test_an_unknown_key_or_value_is_refused(bad):
    with pytest.raises(ValidationError):
        EquivarianceConformalOpConfig(seed=0, **bad)
