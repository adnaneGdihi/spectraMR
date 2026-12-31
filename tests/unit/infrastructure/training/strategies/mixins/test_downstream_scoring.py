from types import SimpleNamespace

import pytest

from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.mixins.downstream_scoring import (
    attach_downstream_scorer,
)


class MetricsMixin:  # stands for the scoring owner of that name
    def validation_step(self):
        raise NotImplementedError


class _Own(MetricsMixin):
    def validation_step(self):
        raise NotImplementedError


def _config(spec):
    scoring = SimpleNamespace(downstream_segmentation=spec, enable_image_metrics=True)
    return SimpleNamespace(validation=SimpleNamespace(scoring=scoring))


def test_it_is_off_without_the_block():
    computer = ValidationMetricsComputer()
    attach_downstream_scorer(_Own(), computer, _config(None))
    assert computer.downstream_scorer is None
    bare = SimpleNamespace(validation=SimpleNamespace(scoring=SimpleNamespace()))
    attach_downstream_scorer(_Own(), computer, bare)
    assert computer.downstream_scorer is None


def test_a_strategy_that_would_not_run_it_is_refused():
    with pytest.raises(ConfigurationError, match="not scored by _Own"):
        attach_downstream_scorer(_Own(), ValidationMetricsComputer(), _config(object()))
