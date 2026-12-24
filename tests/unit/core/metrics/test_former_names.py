"""The frozen former-alias table: read only to name a replacement in an error."""

from __future__ import annotations

import pytest

import spectramr.core.metrics  # noqa: F401  -- import-time registration
from spectramr.core.metrics.former_names import RETIRED_METRIC_NAMES
from spectramr.core.metrics.registry import MetricsRegistry


def test_no_former_alias_is_a_registered_name() -> None:
    registered = set(MetricsRegistry.list_available())
    assert {a for a in RETIRED_METRIC_NAMES if a in registered} == set()


def test_every_target_is_a_registered_metric() -> None:
    registered = set(MetricsRegistry.list_available())
    assert {c for c in RETIRED_METRIC_NAMES.values() if c not in registered} == set()


@pytest.mark.parametrize("former", ["l1", "hallucination_rate", "latency"])
def test_a_former_alias_raises_naming_its_canonical(former: str) -> None:
    with pytest.raises(KeyError, match=f"use '{RETIRED_METRIC_NAMES[former]}'"):
        MetricsRegistry.get(former)


def test_a_canonical_name_in_another_case_still_resolves() -> None:
    assert type(MetricsRegistry.get("PSNR")) is type(MetricsRegistry.get("psnr"))
