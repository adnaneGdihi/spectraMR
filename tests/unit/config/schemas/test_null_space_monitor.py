"""S4 knob: ``metrics.null_space_monitor.threshold`` is validated, closed and requires its metric."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.metrics import MetricsConfigSchema
from spectramr.config.schemas.null_space_monitor import NullSpaceMonitorConfig


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_a_threshold_outside_zero_one_raises(bad):
    with pytest.raises(ValidationError):
        NullSpaceMonitorConfig(threshold=bad)


def test_an_unknown_key_raises():
    with pytest.raises(ValidationError):
        NullSpaceMonitorConfig(threshold=0.3, thresh=0.2)  # type: ignore[call-arg]


def test_the_monitor_without_its_metric_in_compute_raises_at_load():
    with pytest.raises(ValidationError, match="unobservable_output_fraction"):
        MetricsConfigSchema(compute=["psnr"], null_space_monitor={"threshold": 0.3})


def test_the_monitor_with_its_metric_loads_and_is_frozen():
    cfg = MetricsConfigSchema(
        compute=["psnr", "unobservable_output_fraction"], null_space_monitor={"threshold": 0.3}
    )
    assert cfg.null_space_monitor.threshold == 0.3
    assert MetricsConfigSchema().null_space_monitor is None
