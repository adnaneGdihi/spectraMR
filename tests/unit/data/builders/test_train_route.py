"""``data/builders/train_route.py``: the route a dataset and its loader knobs resolve to."""

from __future__ import annotations

import pytest

from spectramr.data.builders.train_route import train_route


@pytest.mark.parametrize(
    ("plain", "full", "route"),
    [(True, False, "plain"), (False, True, "full_slice"), (False, False, "queue")],
)
def test_train_route(plain: bool, full: bool, route: str) -> None:
    assert train_route(plain_loader=plain, full_slice=full) == route


def test_a_plain_dataset_has_no_whole_slice_route() -> None:
    with pytest.raises(ValueError, match="no whole-slice route"):
        train_route(plain_loader=True, full_slice=True)
