"""The lift into the Rust stages: an empty tensor (whose ``data_ptr`` may be null) is lifted and
handed back untouched, and the probability gate draws by ``name`` on a direct call and inside a
chain alike, as ``Transform._plane_draw_probability`` keys it."""

from __future__ import annotations

import torch

import spectramr.data.plane as T
import spectramr.data.plane.project as P


def _subject(**extra):
    x = torch.arange(24, dtype=torch.float32).reshape(1, 4, 3, 2)
    return T.Subject(input=T.ScalarImage(tensor=x), **extra)


def test_an_empty_tensor_entry_and_an_empty_image_lift_and_come_back():
    empty = torch.empty(0)
    s = _subject(coil_keep=empty, blank=T.ScalarImage(tensor=torch.empty(1, 0, 3, 2)))
    out = P.StampAcquiredExtent()(s)
    assert out["coil_keep"].numel() == 0 and out["coil_keep"].dtype == torch.float32
    assert out["blank"].data.shape == (1, 0, 3, 2)


class _Renamed(T.RandomFlip):
    @property
    def name(self) -> str:
        return "renamed_flip"


def test_a_renamed_transform_draws_the_same_gate_directly_and_in_a_chain():
    op = _Renamed(axes=(0,), flip_probability=1.0, p=0.5)
    flipped = []
    for k in range(24):
        with T.draw_scope(f"g{k}", seed=7):
            direct = op(_subject())["input"].data
        with T.draw_scope(f"g{k}", seed=7):
            chained = T.Compose([op])(_subject())["input"].data
        assert torch.equal(direct, chained), k
        flipped.append(not torch.equal(direct, _subject()["input"].data))
    assert any(flipped) and not all(flipped)
