"""The traced compose's recording helpers and the reference-grid and rotation rules both backends share."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from spectramr.data.stage_common import reference_grid, spiral_rotation, traced_members


def test_plane_takes_the_central_slice_of_a_volume() -> None:
    vol = torch.arange(24.0).reshape(1, 2, 3, 4)
    assert torch.equal(traced_members.plane(vol), vol[..., 2])
    assert traced_members.plane(vol[..., 0]).shape == (1, 2, 3)


def test_differs_by_content_shape_and_dtype() -> None:
    a = torch.ones(2, 2)
    assert not traced_members._differs(a.clone(), a)
    assert traced_members._differs(None, a)
    assert traced_members._differs(a.double(), a)


def test_record_members_defers_the_change_test_to_settle() -> None:
    from spectramr.core import snapshot_trace as st

    def double_a(_member, subject):
        return {**subject, "a": subject["a"] * 2}

    trace = st.SnapshotTrace(phase="train", step=0, batched=False)
    with st.active(trace):
        out = traced_members.record_members(
            {"a": torch.ones(2, 2), "b": torch.zeros(2, 2)}, [object()], double_a, dict
        )
    assert torch.equal(out["a"], torch.full((2, 2), 2.0))
    member = trace.stages[1]
    assert set(member.tensors) == {"a", "b"} and "changed" not in member.params
    trace.settle()
    assert set(member.tensors) == set(member.views) == {"a"}
    assert member.params["changed"] == ["a"] and member.settle is None


def test_affine_origins_close_uses_the_tolerance() -> None:
    class _Step:
        _AFFINE_TOLERANCE_MM = reference_grid.AFFINE_TOLERANCE_MM

    a, b = np.eye(4), np.eye(4)
    b[:3, 3] = [9.0, 0.0, 0.0]
    assert reference_grid.affine_origins_close(_Step(), a, b)
    b[:3, 3] = [10.0, 0.0, 0.0]
    assert not reference_grid.affine_origins_close(_Step(), a, b)


def test_linear_rotation_wraps_into_one_turn() -> None:
    angles = spiral_rotation.rotation_angles("linear", 5, 4, seed=0)
    assert angles.dtype == torch.float32
    assert torch.allclose(angles, torch.tensor([0.0, 0.5, 1.0, 1.5, 0.0]) * math.pi)
    with pytest.raises(ValueError, match="Unknown spiral rotation schedule"):
        spiral_rotation.rotation_angles("spin", 5, 4, seed=0)
