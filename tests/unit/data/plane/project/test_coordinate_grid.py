"""``CoordinateGridTransform`` against ``data/transforms/coordinate_grid.py``: the grid bitwise
(torch's float32 ``linspace``), raw indices, the batch axis, disabled and absent-input no-ops."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.config.schemas.data import CoordinateEmissionConfigSchema
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.coordinate_grid")


@pytest.mark.parametrize("shape", [(1, 7, 5, 1), (2, 33, 64, 3), (1, 1, 1, 1)])
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("batch", [True, False])
@pytest.mark.parametrize("enabled", [True, False])
def test_the_grid_is_bitwise_the_owners(shape, normalize, batch, enabled):
    cfg = CoordinateEmissionConfigSchema(
        enabled=enabled, normalize=normalize, include_batch_dim=batch
    )
    e = {"input": ("scalar", torch.zeros(shape)), "x": 1}
    assert_same(owner.CoordinateGridTransform(cfg)(build(owner_tio, e)),
                P.CoordinateGridTransform(cfg)(build(T, e)))  # fmt: skip


def test_no_input_is_a_no_op():
    cfg = CoordinateEmissionConfigSchema(enabled=True)
    e = {"target": ("scalar", torch.zeros(1, 3, 3, 1))}
    assert_same(owner.CoordinateGridTransform(cfg)(build(owner_tio, e)),
                P.CoordinateGridTransform(cfg)(build(T, e)))  # fmt: skip
