"""``_is_multi_stage``: infer takes the multi-stage path for the class, not the label."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.pipelines.infer import _is_multi_stage


def _cfg(strategy_class: str) -> SimpleNamespace:
    return SimpleNamespace(
        training=SimpleNamespace(strategy_class=strategy_class, training_mode=None)
    )


@pytest.mark.parametrize(
    ("strategy_class", "expected"),
    [
        ("multi", True),
        (
            "spectramr.infrastructure.training.strategies.pipeline_strategy.MultiTrainingStrategy",
            True,
        ),
        ("reconstruction", False),
        ("gan", False),
    ],
)
def test_multi_stage_follows_the_strategy_class(strategy_class: str, expected: bool) -> None:
    assert _is_multi_stage(_cfg(strategy_class)) is expected
