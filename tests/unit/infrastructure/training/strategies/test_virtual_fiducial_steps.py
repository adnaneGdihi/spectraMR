"""``virtual_fiducial_steps`` holds the engine hooks of the Virtual-Fiducial strategy."""

from types import SimpleNamespace

from spectramr.infrastructure.training.strategies.virtual_fiducial_steps import (
    step_reporters,
)


def test_no_train_metric_is_reported_in_eval_mode() -> None:
    strategy = SimpleNamespace(generator_model=SimpleNamespace(training=False))

    (reporter,) = step_reporters(strategy)

    assert reporter.report(None) == {}
