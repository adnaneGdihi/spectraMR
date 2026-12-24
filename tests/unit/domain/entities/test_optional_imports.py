"""The optional-import helpers keep one spelling per package, and the retired ones stay gone."""

from __future__ import annotations

import pytest

from spectramr.domain.entities import optional_imports as oi


@pytest.mark.parametrize("name", ["get_h5py", "get_nibabel"])
def test_the_helpers_for_readers_spectramr_io_owns_are_gone(name: str) -> None:
    assert not hasattr(oi, name) and not hasattr(oi.OptionalDependencies, name)
    assert name not in oi.__all__


def test_every_exported_name_exists() -> None:
    assert [n for n in oi.__all__ if not hasattr(oi, n)] == []


def test_a_probe_reports_presence_as_a_bool() -> None:
    assert isinstance(oi.OptionalDependencies.has_h5py(), bool)
    assert oi.has_safetensors() == oi.OptionalDependencies.has_safetensors()
