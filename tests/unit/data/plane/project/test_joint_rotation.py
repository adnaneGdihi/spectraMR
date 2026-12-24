"""``JointKSpaceImageRotation`` against ``data/transforms/joint_rotation.py`` with the owner's element
injected: every dtype within ``ROT_RTOL_PER_PX * max(H, W)`` of the image's peak (the float32 grid's
rounding; float64 and complex128 are rotated in float32, the owner's grid is float64), the roll
exact; refusals and the history are the owner's; native draws are fixed per sample."""

from __future__ import annotations

from functools import partial

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T
from tests.utils.per_sample_seed import per_sample_generator

# run_seed=0 draws what an unseeded stage drew.
_Rotation = partial(P.JointKSpaceImageRotation, run_seed=0)

owner = twin(__name__, "spectramr.data.transforms.joint_rotation")

#: Of the peak, per pixel of the larger extent: an ulp of the normalised float32 grid is
#: ``eps n / 2`` pixels, times a slope of at most ``2 max|x|``, plus a rounding of the grid's
#: product (worst measured 1.2 eps n: 4.5e-5 at 320 x 320, 8.3e-5 at 640 x 512).
ROT_RTOL_PER_PX = 4 * torch.finfo(torch.float32).eps


def _entries(dtype: torch.dtype, shape: tuple, fid: str = "f1") -> dict:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.randn(shape, generator=g, dtype=torch.float64))
    label = (torch.arange(x.numel()).reshape(shape) % 3).float()
    return {
        "input": ("scalar", x.to(dtype)),
        "mri": ("label", label),
        "other": ("scalar", x.real.float()),
        "file_id": fid,
        "slice_index": 2,
    }


def _owner_and_draw(kw: dict, entries: dict):
    def run(owner, owner_tio):
        t = owner.JointKSpaceImageRotation(**kw)
        subject = build(owner_tio, entries)
        gen = per_sample_generator(subject, "joint_rotation", run_seed=t.run_seed, salt=t.seed)
        angle, shift = t._draw_element(gen)
        return t(subject), {"JointKSpaceImageRotation": {"angle": angle, "shift": shift}}

    return twin_run(run, owner, owner_tio)


@pytest.mark.parametrize("group", ["SO2", "SE2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.float64, torch.complex128])
@pytest.mark.parametrize("shape", [(1, 7, 5, 2), (2, 6, 9, 3), (1, 8, 8, 1)])
def test_rotation_is_the_owners_given_its_element(group, dtype, shape) -> None:
    kw = {"group": group, "max_shift_px": 3, "seed": 5, "run_seed": 11}
    e = _entries(dtype, shape)
    want, given = _owner_and_draw(kw, e)
    got = native.plane_stage_apply(_Rotation(**kw), build(T, e), None, given)
    rtol = ROT_RTOL_PER_PX * max(shape[1], shape[2])
    tol = rtol * float(want["input"].data.abs().max())
    assert_same(want, got, atol={"input": tol, "mri": rtol * 2.0}, history=False)


def test_history_is_the_owners() -> None:
    e = _entries(torch.float32, (1, 5, 6, 1))
    want = owner.JointKSpaceImageRotation(seed=1)(build(owner_tio, e))
    with T.draw_scope("f1", pass_index=0, seed=1):
        got = _Rotation(seed=1)(build(T, e))
    assert history(got) == history(want)


def test_native_draws_are_fixed_per_sample_and_differ_between_samples() -> None:
    outs = []
    for fid, p in (("a", 0), ("a", 1), ("b", 0)):
        with T.draw_scope("s", pass_index=p, seed=1):
            out = _Rotation(group="SE2", run_seed=2)(
                build(T, _entries(torch.float32, (1, 9, 7, 1), fid))
            )
        outs.append(out["input"].data)
    assert torch.equal(outs[0], outs[1]) and not torch.equal(outs[0], outs[2])


def test_a_draw_outside_a_draw_scope_raises() -> None:
    with pytest.raises(RuntimeError, match="draw_scope"):
        _Rotation()(build(T, _entries(torch.float32, (1, 4, 4, 1))))


@pytest.mark.parametrize(
    "kw", [{"group": "SE3"}, {"angle_distribution": "normal"}], ids=["group", "distribution"]
)
def test_bad_options_raise_the_owners_error(kw: dict) -> None:
    with pytest.raises(ValueError) as want:
        owner.JointKSpaceImageRotation(**kw)
    with pytest.raises(ValueError) as got:
        _Rotation(**kw)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize(
    ("kw", "make"),
    [
        ({}, lambda: torch.ones(1, 4, 4, 1, dtype=torch.int64)),
        ({"group": "SE2", "max_shift_px": -2}, lambda: torch.ones(1, 4, 4, 1)),
    ],
    ids=["int64", "negative_shift"],
)
def test_apply_errors_are_the_owners(kw: dict, make) -> None:
    e = {"input": ("scalar", make()), "file_id": "f1"}
    with pytest.raises((ValueError, RuntimeError)) as want:
        owner.JointKSpaceImageRotation(**kw)(build(owner_tio, e))
    with T.draw_scope("f1", seed=1), pytest.raises(type(want.value)) as got:
        _Rotation(**kw)(build(T, e))
    assert str(got.value) == str(want.value)


def test_float16_is_refused_by_name() -> None:
    e = {"input": ("scalar", torch.ones(1, 4, 4, 1, dtype=torch.float16)), "file_id": "f1"}
    with T.draw_scope("f1", seed=1), pytest.raises(TypeError, match="half-precision grid"):
        _Rotation()(build(T, e))
