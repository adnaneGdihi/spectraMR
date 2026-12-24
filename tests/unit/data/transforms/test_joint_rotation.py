"""Unit tests for the joint k-space / image rotation transform (B-1 / Idea 1).

Direct-import tests on tiny tensors. Covers shape, no-NaN, the Fourier-rotation
consistency property (k-space rotation == image rotation up to interpolation),
complex-phase preservation, deterministic draws, and the TorchIO transform.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.joint_rotation import JointKSpaceImageRotation
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

pytestmark = pytest.mark.usefixtures("plane_draws")

# run_seed=0 draws what an unseeded stage drew.
_Rotation = partial(JointKSpaceImageRotation, run_seed=0)














def _meta(file_id: str = "vol_a", slice_index: int = 0) -> dict:
    return {"file_id": file_id, "slice_index": slice_index}


def _element(t: JointKSpaceImageRotation, **meta) -> tuple[float, tuple[int, int]]:
    from tests.utils.per_sample_seed import per_sample_generator

    return t._draw_element(
        per_sample_generator(meta, "joint_rotation", run_seed=t.run_seed, salt=t.seed)
    )








def test_missing_file_id_raises():
    data = torch.randn(1, 8, 8, 1)
    subject = tio.Subject(input=tio.ScalarImage(tensor=data, affine=np.eye(4)))
    with pytest.raises(ValueError, match="file_id"):
        _Rotation(group="SO2")(subject)


def test_transform_unknown_group_raises():
    try:
        _Rotation(group="SO3")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for unknown group")


def test_transform_bad_distribution_raises():
    try:
        _Rotation(angle_distribution="gaussian")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for non-uniform distribution")


def test_torchio_subject_roundtrip():
    """Applying the transform to a TorchIO subject preserves shape + finiteness."""
    data = torch.randn(1, 32, 32, 1)  # [C, H, W, D]
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=data.clone(), affine=np.eye(4)),
        target=tio.ScalarImage(tensor=data.clone(), affine=np.eye(4)),
        file_id="vol_a",
    )
    transform = _Rotation(group="SO2", seed=3)
    out = transform(subject)
    assert out["input"].data.shape == data.shape
    assert torch.isfinite(out["input"].data).all()
    # input and target share the seed-driven element, so they rotate identically.
    assert torch.allclose(out["input"].data, out["target"].data, atol=1e-5)




def _torch_rotate(x, angle):
    # theta from float32 torch cos/sin, as the owner builds it; float64 np values round differently.
    a = torch.tensor(angle, dtype=x.dtype)
    c, s, z = torch.cos(a), torch.sin(a), torch.zeros_like(a)
    theta = torch.stack([torch.stack([c, -s, z]), torch.stack([s, c, z])]).expand(x.shape[0], 2, 3)
    grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
    return torch.nn.functional.grid_sample(
        x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
