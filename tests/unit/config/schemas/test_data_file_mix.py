"""``data.domain.file_mix``: whether a fastMRI file list may mix k-space and image-only files
(owner ruling 2026-12-09). Refusing is the default; an unknown value fails at load."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data import DataConfigSchema


def test_defaults_to_refuse():
    assert DataConfigSchema().domain.file_mix == "refuse"


def test_per_file_is_accepted():
    assert DataConfigSchema(domain={"file_mix": "per_file"}).domain.file_mix == "per_file"


def test_an_unknown_value_fails_at_load():
    with pytest.raises(ValidationError, match="file_mix"):
        DataConfigSchema(domain={"file_mix": "both"})
