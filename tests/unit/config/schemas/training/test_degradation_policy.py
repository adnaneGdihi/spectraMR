"""Unknown names and impossible combinations are refused at load."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.degradation_policy import DegradationPolicyConfig

GOOD: dict[str, Any] = {"axes": ["complex_gaussian"], "attributes": ["tenengrad_variance"]}


def test_defaults_are_the_policy_on_the_batch_target() -> None:
    cfg = DegradationPolicyConfig(**GOOD)
    assert (cfg.method, cfg.target, cfg.samples) == ("policy_gradient", "batch", 4)


@pytest.mark.parametrize(
    "change",
    [
        {"axes": ["warp_drive"]},
        {"attributes": ["psnr"]},
        {"method": "sarsa"},
        {"method": "regression"},
        {"learning_rate": 1.0},
    ],
)
def test_refused(change: dict) -> None:
    with pytest.raises((ValidationError, ValueError)):
        DegradationPolicyConfig(**{**GOOD, **change})


def test_a_delay_and_a_motion_range_are_read() -> None:
    ranges = {
        "gradient_delay": {"start": 0.0, "end": 0.4},
        "rigid_motion": {"start": 0.0, "end": 4.0},
    }
    cfg = DegradationPolicyConfig(**{**GOOD, "axes": list(ranges), "severity_axes": ranges})
    assert cfg.severity_axes["rigid_motion"].end == 4.0


@pytest.mark.parametrize(
    ("ranges", "reason"),
    [
        ({"gradient_delay": {"start": 0.0, "end": 0.4}}, "not in axes"),
        ({"complex_gaussian": {"start": 0.0, "end": 0.1, "n_steps": 4}}, "n_steps"),
        ({"complex_gaussian": {"start": 0.1, "end": 0.1}}, "must differ"),
    ],
)
def test_a_range_nothing_reads_is_refused(ranges: dict, reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        DegradationPolicyConfig(**{**GOOD, "severity_axes": ranges})
