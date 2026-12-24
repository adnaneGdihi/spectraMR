"""Training tests share one installed seed plan: the run installs it before any strategy is built."""

import pytest


@pytest.fixture(autouse=True, scope="module")
def _installed_seed_plan():
    from spectramr.core import seeding

    previous = seeding._ACTIVE
    if previous is None:
        seeding._ACTIVE = seeding.SeedPlan(master=0)
    yield
    seeding._ACTIVE = previous
