"""Pairs ``samplers_partition.py``: containers sharing a volume stay on one rank."""

import pytest

from spectramr.data.container_partition import partition_containers


def test_volume_sharing_containers_land_on_one_rank() -> None:
    volumes = [["a"], ["a"], ["b"], ["c"]]
    by_container = {0: [0, 1], 1: [2], 2: [3, 4, 5], 3: [6]}
    shares = partition_containers(volumes, by_container, 2)
    owner = {c: r for r, share in enumerate(shares) for c in share}
    assert owner[0] == owner[1]
    assert sorted(c for share in shares for c in share) == [0, 1, 2, 3]


def test_single_rank_takes_everything() -> None:
    assert partition_containers([["a"], ["b"]], {}, 1) == [[0, 1]]


def test_more_ranks_than_containers_raises() -> None:
    with pytest.raises(ValueError, match="cannot be split"):
        partition_containers([["a"]], {}, 2)
