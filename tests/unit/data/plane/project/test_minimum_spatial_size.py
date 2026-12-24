"""``_EnsureMinimumSpatialSize`` against ``data/transforms/minimum_spatial_size.py``: zero padding
bitwise in every plane dtype, the stamp shifted, images re-added last with their class, no-ops."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.minimum_spatial_size")


def _entries(dtype=torch.float32, stamp=True):
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(2, 5, 4, 3, generator=g) * 10).to(dtype)
    e = {
        "input": ("scalar", x),
        "meta": 3,
        "mask": ("label", torch.ones(1, 5, 4, 3)),
        "target": ("scalar", x),
    }
    if stamp:
        e["acquired_extent"] = torch.tensor([0, 0, 0, 5, 4, 3])
    return e


def _run(entries, size):
    want = owner._EnsureMinimumSpatialSize(size)(build(owner_tio, entries))
    got = P._EnsureMinimumSpatialSize(size)(build(T, entries))
    assert_same(want, got)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.int16])
@pytest.mark.parametrize("size", [(8, 7), (8, 4, 6), (5, 4, 3), (2, 2, 1), (9, 1, 9)])
def test_padding_is_bitwise_the_owners(dtype, size):
    _run(_entries(dtype), size)


def test_an_unstamped_subject_is_padded_alike():
    _run(_entries(stamp=False), (7, 7))
