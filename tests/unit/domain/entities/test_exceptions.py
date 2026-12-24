"""Tests for the back-compat ``domain.entities.exceptions`` module.

Targets ``spectramr.domain.entities.exceptions``. Distinct from
``spectramr.domain.exceptions`` (note the spelling — ``SPECTRAMRError`` vs.
``SpectraMRError``); kept for cluster-stale-code back-compat. The names are
aliases of the canonical classes, so either spelling catches the other.
"""

from __future__ import annotations

import pytest

from spectramr.domain.entities.exceptions import (
    BufferAllocationError,
    ConfigurationError,
    SPECTRAMRError,
)

ALL_EXCEPTIONS = [ConfigurationError, BufferAllocationError]


def test_base_extends_python_exception() -> None:
    assert issubclass(SPECTRAMRError, Exception)


@pytest.mark.parametrize("exc_cls", ALL_EXCEPTIONS)
def test_subclasses_inherit_base(exc_cls: type) -> None:
    """Both subclasses descend from ``SPECTRAMRError``."""
    assert issubclass(exc_cls, SPECTRAMRError)


@pytest.mark.parametrize("exc_cls", ALL_EXCEPTIONS)
def test_can_be_raised_and_caught_via_base(exc_cls: type) -> None:
    """A ``except SPECTRAMRError`` block catches every domain.entities exception."""
    with pytest.raises(SPECTRAMRError):
        raise exc_cls("test")


def test_subclasses_remain_distinct() -> None:
    """``except ConfigurationError`` does not catch ``BufferAllocationError``."""
    with pytest.raises(BufferAllocationError):
        try:
            raise BufferAllocationError("oom")
        except ConfigurationError:
            pytest.fail("Sibling exception should not be caught here")


def test_message_preserved_via_str() -> None:
    err = ConfigurationError("missing key")
    assert str(err) == "missing key"


def test_names_alias_the_domain_exceptions() -> None:
    """PLANTED: two unrelated ConfigurationError classes let an ``except`` miss the other one."""
    from spectramr.domain import exceptions as canonical

    assert SPECTRAMRError is canonical.SpectraMRError
    assert ConfigurationError is canonical.ConfigurationError
    with pytest.raises(ConfigurationError):
        raise canonical.ConfigurationError("raised from the canonical module")
