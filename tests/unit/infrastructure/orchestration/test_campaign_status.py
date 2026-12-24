"""``ExperimentStatus`` keeps its terminal/evaluable semantics in its own module."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.orchestration.campaign_state import CampaignState
from spectramr.infrastructure.orchestration.campaign_status import ExperimentStatus


def _exp(status: str, **kw) -> ExperimentStatus:
    return ExperimentStatus(name="a", config_path="a.yaml", status=status, **kw)


@pytest.mark.parametrize(
    ("status", "terminal"),
    [("completed", True), ("failed", True), ("running", False), ("conversion_pending", False)],
)
def test_is_terminal_follows_status(status, terminal):
    assert _exp(status).is_terminal is terminal


def test_evaluable_needs_a_checkpoint():
    assert not _exp("completed").is_evaluable
    assert _exp("completed", checkpoint_path="c.pt").is_evaluable


def test_campaign_state_holds_the_same_class():
    assert CampaignState.model_fields["experiments"].annotation == list[ExperimentStatus]
