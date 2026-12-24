"""One real arm, loaded once, for the extractor tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.settings import TrainingSettings

ARMS = Path(__file__).resolve().parents[5] / "experiments/inprogress"


@pytest.fixture(scope="session")
def ssdu_settings() -> TrainingSettings:
    return TrainingSettings.from_yaml(ARMS / "self_supervised/ssdu_m4raw_r4.yaml")
