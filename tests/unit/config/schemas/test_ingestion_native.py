"""``data.ismrmrd.include``: the category set is closed, repeats and a disabled block raise."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data import IsmrmrdConfigSchema


def test_include_defaults_to_imaging_rows_only() -> None:
    assert IsmrmrdConfigSchema().include == []


def test_known_categories_are_accepted() -> None:
    cfg = IsmrmrdConfigSchema(enabled=True, include=["noise", "phase_stabilization"])
    assert cfg.include == ["noise", "phase_stabilization"]


@pytest.mark.parametrize("payload", [{"include": ["bogus"]}, {"include": ["imaging"]}])
def test_an_unknown_category_raises(payload) -> None:
    with pytest.raises(ValidationError):
        IsmrmrdConfigSchema(enabled=True, **payload)


def test_a_repeated_category_raises() -> None:
    with pytest.raises(ValidationError, match="repeats a category"):
        IsmrmrdConfigSchema(enabled=True, include=["noise", "noise"])


def test_include_on_a_disabled_block_raises_instead_of_doing_nothing() -> None:
    with pytest.raises(ValidationError, match="no-op"):
        IsmrmrdConfigSchema(enabled=False, include=["noise"])
