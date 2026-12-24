"""``infer`` refuses an arm that declares ``validation.scoring.test_time_optimization``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference.inference_factory import resolve_inference_family


def test_planted_a_test_time_optimization_arm_is_refused_before_any_strategy_resolves() -> None:
    config = SimpleNamespace(
        validation=SimpleNamespace(
            scoring=SimpleNamespace(
                test_time_optimization=SimpleNamespace(objective="bloch_signal")
            )
        )
    )
    with pytest.raises(ConfigurationError, match=r"Score it through validation\."):
        resolve_inference_family(config)
