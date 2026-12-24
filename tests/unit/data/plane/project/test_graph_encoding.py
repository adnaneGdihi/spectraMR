"""``GraphEncodingTransform`` refusals and bad options on the plane. Values (the full grid in float32
and float64, complex and integer inputs, a subsample under native draws) are pinned by
``project+[graph_encoding]`` in ``_golden_det.py``."""

from __future__ import annotations

from functools import partial

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane.project._parity import build
from tests.unit.data.plane.project._parity import plane as T

# run_seed=0 draws what an unseeded stage drew.
_Graph = partial(P.GraphEncodingTransform, run_seed=0)

SHAPE = (2, 6, 5, 3)


def _entries(dtype=torch.float32, fid: str = "f1") -> dict:
    x = ((torch.arange(2 * 6 * 5 * 3) % 13).to(dtype).reshape(SHAPE) * 0.5) - 2
    return {"kspace": ("scalar", x), "file_id": fid}


def test_subsample_outside_a_draw_scope_raises() -> None:
    with pytest.raises(RuntimeError, match="draw_scope"):
        _Graph(max_nodes=16)(build(T, _entries()))


def test_subsample_without_file_id_raises() -> None:
    with T.draw_scope("f1", seed=1), pytest.raises(ValueError, match="file_id"):
        _Graph(max_nodes=16)(build(T, _entries(fid="")))


@pytest.mark.parametrize("kw", [{"max_nodes": 0}, {"k_neighbors": 0}, {"max_nodes": True}])
def test_bad_options_raise(kw: dict) -> None:
    with pytest.raises(ValueError):
        _Graph(**kw)
