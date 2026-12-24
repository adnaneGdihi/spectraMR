"""A plane draw scope for tests that call a random transform outside a loader.

A module opts in with ``pytestmark = pytest.mark.usefixtures("plane_draws")``.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest


@pytest.fixture
def plane_draws() -> Iterator[None]:
    from spectramr.data.plane.draws import draw_scope

    with draw_scope("test", seed=0):
        yield
