"""The spacing_resample block: default unchanged, stray and unknown options refused."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.spacing_resample import SpacingResampleConfig


def test_the_default_is_the_area_average():
    assert SpacingResampleConfig().resolved() == {"method": "area"}


def test_kspace_resolves_its_window():
    assert SpacingResampleConfig(method="kspace").resolved()["apodization"] == 0.6
    assert SpacingResampleConfig(method="kspace", apodization=0.0).resolved()["apodization"] == 0.0


@pytest.mark.parametrize(
    "bad",
    [{"method": "sinc"}, {"apodization": 0.5}, {"method": "kspace", "apodization": 1.5}],
)
def test_unknown_or_unread_options_raise(bad):
    with pytest.raises(ValidationError):
        SpacingResampleConfig(**bad)
