"""A seed plan for route builders called directly: ``create_datasets`` binds one in production."""

from __future__ import annotations

import pytest

from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator


@pytest.fixture(autouse=True)
def _bound_seed_plan(monkeypatch: pytest.MonkeyPatch) -> SeedPlan:
    plan = SeedPlan(master=0)
    monkeypatch.setattr(DatasetInstantiator, "_seed_plan", plan, raising=False)
    return plan
