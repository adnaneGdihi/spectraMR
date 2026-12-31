"""An index-preserving wrapper forwards the volume mapping of the dataset under it."""

from __future__ import annotations

from typing import ClassVar

import pytest

from spectramr.data.volume_map import ForwardsVolumeMap
from spectramr.infrastructure.builders.directors.volume_sampling import _build_slice_sampler


class _Base:
    _index_map: ClassVar = [(0, 0), (1, 0)]
    _max_resident_volumes = 6

    def container_volume_paths(self):
        return [frozenset({"a"}), frozenset({"b"})]


class _Wrapper(ForwardsVolumeMap):
    def __init__(self, inner) -> None:
        self.inner = inner


def test_the_wrapper_reports_the_inner_map_and_budget() -> None:
    w = _Wrapper(_Base())
    assert w._index_map == [(0, 0), (1, 0)]
    assert w._max_resident_volumes == 6
    assert w.container_volume_paths() == [frozenset({"a"}), frozenset({"b"})]


def test_a_wrapper_over_a_dataset_without_the_map_reports_no_map() -> None:
    """getattr with a default must see the absence, not a stale or invented map."""
    w = _Wrapper(object())
    assert getattr(w, "_index_map", None) is None
    with pytest.raises(AttributeError):
        w.container_volume_paths()


def test_an_index_map_without_volume_paths_falls_back_to_the_plain_order() -> None:
    """``SliceVolumeDataset`` has an index map and no volume paths."""

    class _Slab:
        _index_map: ClassVar = [(0, 0)]

    assert getattr(_Wrapper(_Slab()), "container_volume_paths", None) is None
    assert _build_slice_sampler(_Wrapper(_Slab()), seed=0) is None


def test_forwarding_composes_through_nested_wrappers() -> None:
    assert _Wrapper(_Wrapper(_Base()))._max_resident_volumes == 6
