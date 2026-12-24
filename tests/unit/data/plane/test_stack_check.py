"""Every stack in the plane refuses a mismatched batch through one check
(``sample::batch::stackable``): the tensor stack, the Python item path's collate and the Rust
item path's collate raise torch.stack's own error."""

from __future__ import annotations

import pytest
import torch

from tests.unit.data.plane._cases import plane

native = pytest.importorskip("spectramr.data.plane._native", exc_type=ImportError).native


def _torch_error(a, b) -> tuple[type, str]:
    with pytest.raises(Exception) as info:
        torch.stack([a, b])
    return info.type, str(info.value)


def _dataset():
    shapes = [(1, 4, 4, 3), (1, 4, 4, 2)]
    return plane.SubjectsDataset(
        [plane.Subject(t=plane.ScalarImage(tensor=torch.zeros(s))) for s in shapes]
    )


def _python_collate(subjects):
    return plane.SubjectsLoader._collate(subjects)


def test_every_stack_route_raises_torchs_error_for_a_shape_mismatch():
    a, b = torch.zeros(1, 4, 4, 3), torch.zeros(1, 4, 4, 2)
    want = _torch_error(a, b)
    with pytest.raises(Exception) as info:
        native.plane_stack([a, b])
    assert (info.type, str(info.value)) == want
    for collate in (None, _python_collate):  # the Rust item path, then the Python one
        loader = plane.SubjectsLoader(_dataset(), batch_size=2, collate_fn=collate)
        with pytest.raises(Exception) as info:
            list(loader)
        assert (info.type, str(info.value)) == want
