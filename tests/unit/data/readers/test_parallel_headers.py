"""``map_headers`` keeps the serial loop's order and its first error."""

from __future__ import annotations

import time

import pytest

from spectramr.data.readers.parallel_headers import map_headers

pytestmark = pytest.mark.unit


def test_results_keep_the_input_order() -> None:
    def read(i: int) -> int:
        time.sleep(0.01 * (5 - i))
        return i * i

    assert map_headers(read, range(5)) == [0, 1, 4, 9, 16]
    assert map_headers(read, []) == []


def test_the_first_failing_path_in_input_order_raises() -> None:
    def read(i: int) -> int:
        time.sleep(0.01 * (4 - i))
        if i in (1, 3):
            raise ValueError(f"path {i}")
        return i

    with pytest.raises(ValueError, match="path 1"):
        map_headers(read, range(4))
