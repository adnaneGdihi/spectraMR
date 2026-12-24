"""``core.shape_contracts`` owns the optional jaxtyping + beartype pair."""

from __future__ import annotations

import importlib
import logging
import sys

import pytest

import spectramr.core.shape_contracts as shape_contracts


def _reload_without(monkeypatch: pytest.MonkeyPatch, missing: str):
    monkeypatch.setitem(sys.modules, missing, None)  # makes `import <missing>` raise ImportError
    return importlib.reload(shape_contracts)


@pytest.fixture(autouse=True)
def _restore_module():
    yield
    importlib.reload(shape_contracts)


def test_a_missing_beartype_does_not_report_jaxtyping_missing(monkeypatch):
    """The #341 shape: one shared ``try`` made both packages read as absent."""
    mod = _reload_without(monkeypatch, "beartype")
    assert mod.HAVE_JAXTYPING is True
    assert mod.HAVE_BEARTYPE is False
    assert mod.CONTRACTS_ACTIVE is False


def test_a_missing_jaxtyping_does_not_report_beartype_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "beartype", sys.modules.get("beartype") or object())
    mod = _reload_without(monkeypatch, "jaxtyping")
    assert mod.HAVE_JAXTYPING is False
    assert mod.HAVE_BEARTYPE is True
    assert mod.CONTRACTS_ACTIVE is False


def test_inactive_contracts_return_the_function_itself(monkeypatch):
    mod = _reload_without(monkeypatch, "beartype")

    def fn(x: int) -> int:
        return x

    assert mod.shape_checked(fn) is fn


def test_the_missing_package_is_named_in_the_log(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="spectramr.core.shape_contracts"):
        _reload_without(monkeypatch, "beartype")
    messages = [r.getMessage() for r in caplog.records]
    assert any("beartype not importable" in m for m in messages), messages
