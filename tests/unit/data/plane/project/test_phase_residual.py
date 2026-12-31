"""``PhaseResidualTransform`` against ``data/transforms/phase_residual.py``. The owner on ``dev``
still hands ``avg_pool2d`` a 5-D tensor for every image and raises (the fix, PR #4753, was closed
unmerged); the stage computes what that fix specified: a ``k x k`` box over each ``(X, Y)`` plane
of each channel and depth slice, clipped at the border, real input made complex by
``_to_complex``, and a ``TypeError`` naming the key for any other dtype. So the stage is checked
against that specification written out below, and the owner's defect is pinned on its own; absent
keys are skipped; the constructor's check is the owner's."""

from __future__ import annotations

import pytest
import torch
from torch.nn.functional import avg_pool2d

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio, recorded
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.phase_residual")


def _signed_magnitude() -> torch.Tensor:
    """An odd channel count (phase 0 or pi) with one negative voxel, so no window's phasor sum
    cancels: a cancelling sum makes the background ``atan2`` of rounding noise."""
    x = torch.rand(3, 4, 4, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    x += 0.1
    x[:, 1, 1, :] *= -1
    return x


FLOATS = [
    torch.randn(2, 5, 6, 3, generator=torch.Generator().manual_seed(0)),
    _signed_magnitude(),
    torch.randn(3, 5, 6, 1, dtype=torch.complex64, generator=torch.Generator().manual_seed(2)),
    torch.randn(1, 0, 4, 1),
]
INTEGERS = [torch.ones(2, 4, 4, 1, dtype=torch.int16), torch.ones(1, 4, 4, 1, dtype=torch.uint8)]
KEYS = ("missing", "input", "other")


def _subject(tio, x):
    return build(tio, {"input": ("scalar", x), "other": ("scalar", x.clone())})


def _specified(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    """PR #4753's residual, in float64: the background is the angle of the in-bounds phasor sum
    over each ``(X, Y)`` plane, and the residual the wrapped phase minus it."""
    if torch.is_complex(x):
        z = x.to(torch.complex128)
    elif x.shape[0] % 2 == 0:
        half = x.shape[0] // 2
        z = torch.complex(x[:half].double(), x[half:].double())
    else:
        z = torch.complex(x.double(), torch.zeros_like(x, dtype=torch.float64))
    c, w, h, d = z.shape
    if z.numel() == 0:
        return torch.zeros(z.shape, dtype=torch.float64)
    phase = torch.angle(z)
    unit = torch.view_as_real(torch.polar(torch.ones_like(phase), phase))
    batch = unit.permute(0, 3, 4, 1, 2).reshape(c * d, 2, w, h)
    smooth = avg_pool2d(batch, k, stride=1, padding=k // 2).reshape(c, d, 2, w, h)
    smooth = smooth.permute(0, 3, 4, 1, 2)
    background = torch.atan2(smooth[..., 1], smooth[..., 0])
    return torch.angle(torch.polar(torch.ones_like(phase), phase - background))


@pytest.mark.parametrize("x", FLOATS + INTEGERS)
def test_the_owner_raises_on_every_image(x):
    """The owner stage cannot run on an image, so the plane class is the one registered."""
    with pytest.raises((RuntimeError, ValueError)):
        owner.PhaseResidualTransform(3, keys=KEYS)(_subject(owner_tio, x))


@pytest.mark.parametrize("x", FLOATS)
def test_the_stage_computes_the_specified_residual(x):
    out = P.PhaseResidualTransform(3, keys=KEYS)(_subject(T, x))
    assert list(out.keys()) == ["input", "other", "phase_residual_input", "phase_residual_other"]
    want = _specified(x)
    real = torch.float32 if x.dtype in (torch.float32, torch.complex64) else torch.float64
    for key in ("phase_residual_input", "phase_residual_other"):
        got = out[key].data
        assert (got.dtype, tuple(got.shape)) == (real, tuple(want.shape)), key
        gap = torch.angle(torch.polar(torch.ones_like(want), got.double() - want))
        assert gap.numel() == 0 or gap.abs().max().item() <= 1e-5, key


@pytest.mark.parametrize("x", INTEGERS)
def test_any_other_dtype_raises_a_type_error_naming_the_key(x):
    with pytest.raises(TypeError, match=rf'got {x.dtype} \("input"\)'):
        P.PhaseResidualTransform(3, keys=KEYS)(_subject(T, x))


def test_absent_keys_leave_the_subject_unchanged():
    e = {"input": ("scalar", torch.randn(1, 4, 4, 1))}
    want = owner.PhaseResidualTransform(keys=("missing",))(build(owner_tio, e))
    e = recorded(want, e, "input")
    assert_same(want, P.PhaseResidualTransform(keys=("missing",))(build(T, e)))


@pytest.mark.parametrize("k", [0, 4, -3])
def test_the_constructor_check_is_the_owners(k):
    for mod in (owner, P):
        with pytest.raises(ValueError, match=f"positive odd integer; got {k}$"):
            mod.PhaseResidualTransform(k)
