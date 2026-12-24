"""The typed generator params refuse a wrong type and pass a backbone's own knobs through."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.models.generators.kspace_cold_diffusion_params import validate_generator_kwargs


def test_a_backbone_knob_the_model_does_not_name_passes_through() -> None:
    validate_generator_kwargs({"depth": 4, "mlp_ratio": 4.0, "sampler_sigma": 0.0})


@pytest.mark.parametrize(
    "bad", [{"sampler_sigma": "high"}, {"force_pure_kspace": "maybe"}, {"sampler_seed": [1]}]
)
def test_a_declared_value_of_the_wrong_type_is_refused(bad) -> None:
    with pytest.raises(ValidationError):
        validate_generator_kwargs(bad)
