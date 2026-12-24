"""``resolved_once``: a value derived from a frozen config is resolved once per config object."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

from spectramr.infrastructure.training.strategies.diffusion import resolved_once

pytestmark = pytest.mark.unit


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)
    flag: bool = True


def _counting():
    calls = []

    def resolve(config):
        calls.append(config)
        return config.flag

    return calls, resolve


def test_a_frozen_config_is_resolved_once() -> None:
    calls, resolve = _counting()
    host = SimpleNamespace(config=_Frozen())
    assert all(resolved_once(host, "k", resolve) is True for _ in range(5))
    assert len(calls) == 1


def test_a_new_config_object_is_resolved_again() -> None:
    calls, resolve = _counting()
    host = SimpleNamespace(config=_Frozen())
    resolved_once(host, "k", resolve)
    host.config = _Frozen(flag=False)
    assert resolved_once(host, "k", resolve) is False
    assert len(calls) == 2


def test_a_mutable_config_is_read_live() -> None:
    """Planted: a test host's SimpleNamespace config changes between calls."""
    calls, resolve = _counting()
    host = SimpleNamespace(config=SimpleNamespace(flag=True))
    resolved_once(host, "k", resolve)
    host.config.flag = False
    assert resolved_once(host, "k", resolve) is False
    assert len(calls) == 2
