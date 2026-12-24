"""The intensity adapters against ``data/transforms/intensity_augmentation.py`` given the owner's
draws (recorded while it runs): brightness bitwise in every dtype the owner
reads, contrast to float32 rounding of the mean, Rician noise to one ulp of torch's ``sqrt``,
motion blur to the float32 rounding of the owner's ``conv3d`` and kernel; include/exclude,
refusals and errors, native draws by range."""

from __future__ import annotations

import pickle

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.intensity_augmentation")


def _entries(dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(2, 6, 5, 3, generator=g) * 9 + 4).to(dtype)
    return {
        "input": ("scalar", x),
        "target": ("scalar", (x * 2) if dtype != torch.uint8 else x),
        "mask": ("label", torch.ones(1, 6, 5, 3)),
    }


def _owner(t, entries):
    """The owner's output and its factors, recorded at ``_sample_uniform``."""

    def run(mod, tio, t):
        factors, draw = [], mod._sample_uniform
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod, "_sample_uniform", lambda *a: factors.append(draw(*a)) or factors[-1])
            return t(build(tio, entries)), {type(t).__name__: {"factors": factors}}

    return twin_run(run, owner, owner_tio, t)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.int16, torch.uint8]
)
@pytest.mark.parametrize("kw", [{}, {"exclude": ("target",)}])
def test_brightness_is_bitwise_the_owners(dtype, kw):
    e = _entries(dtype)
    want, given = _owner(owner.RandomBrightness((0.5, 1.5), **kw), e)
    got = native.plane_stage_apply(P.RandomBrightness((0.5, 1.5), **kw), build(T, e), None, given)
    assert_same(want, got, history=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_contrast_is_the_owners_to_the_rounding_of_its_mean(dtype):
    e = _entries(dtype)
    want, given = _owner(owner.RandomContrast((0.8, 1.2)), e)
    got = native.plane_stage_apply(P.RandomContrast((0.8, 1.2)), build(T, e), None, given)
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert_same(want, got, atol={"input": tol, "target": tol}, history=False)


def test_contrast_of_an_integer_image_raises_as_the_owner():
    for tio, mod in ((owner_tio, owner), (T, P)):
        with pytest.raises(RuntimeError, match="mean"), T.draw_scope("s", pass_index=0, seed=1):
            mod.RandomContrast((0.8, 1.2))(build(tio, _entries(torch.int16)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rician_noise_is_the_owners_given_its_fields(dtype):
    e = _entries(dtype)

    def run(mod, tio):
        drawn, randn_like = [], torch.randn_like
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(torch, "randn_like", lambda x: drawn.append(randn_like(x)) or drawn[-1])
            return mod.RandomRicianNoise(0.7)(build(tio, e)), drawn

    want, drawn = twin_run(run, owner, owner_tio)
    fields = list(zip(drawn[::2], drawn[1::2], strict=True))
    replay = {"RandomRicianNoise": {"fields": fields}}
    got = native.plane_stage_apply(P.RandomRicianNoise(0.7), build(T, e), None, replay)
    tol = 4e-6 if dtype == torch.float32 else 1e-13
    assert_same(want, got, atol={"input": tol, "target": 2 * tol}, history=False)


def test_native_draws_stay_in_range_and_follow_the_scope():
    outs = []
    for seed in (1, 1, 2):
        with T.draw_scope("s", pass_index=0, seed=seed):
            outs.append(P.RandomBrightness((2.0, 3.0))(build(T, _entries()))["input"].data)
    ratio = outs[0] / _entries()["input"][1]
    assert torch.equal(outs[0], outs[1]) and not torch.equal(outs[0], outs[2])
    assert float(ratio.min()) >= 1.999 and float(ratio.max()) <= 3.001


@pytest.mark.parametrize("cls, arg", [("RandomBrightness", (0.5, 1.5)), ("RandomContrast", (0.8, 1.2)),
                                      ("RandomRicianNoise", 0.1)])  # fmt: skip
def test_history_is_the_owners(cls, arg):
    want = getattr(owner, cls)(arg, exclude=("target",))(build(owner_tio, _entries()))
    with T.draw_scope("s", pass_index=0, seed=0):
        got = getattr(P, cls)(arg, exclude=("target",))(build(T, _entries()))
    assert history(want) == history(got)


def _volume(dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(2, 9, 8, 7, generator=g, dtype=torch.float64) * 30).to(dtype)
    return {
        "input": ("scalar", x),
        "target": ("scalar", x * 2),
        "mask": ("label", (x[:1] > 0).float()),
    }


def _blur_tol(e, k):
    # The owner's float32 sum of K = k^3 products plus (K + 2) eps32 on each weight.
    big = k**3
    return {n: 2 * (big + 2) * 2.0**-23 * float(v[1].abs().max()) for n, v in e.items()}


@pytest.mark.parametrize("k, a", [(3, 0.5), (5, 2.0), (7, 0.1)])
@pytest.mark.parametrize("kw", [{}, {"exclude": ("target",)}])
def test_motion_blur_is_the_owners_given_its_direction(k, a, kw):
    e = _volume()
    torch.manual_seed(k)
    t = owner.RandomMotionBlur(a, blur_kernel_size=k, **kw)
    want = t(build(owner_tio, e))
    given = {"RandomMotionBlur": {"direction": t.blur.motion_direction}}
    got = native.plane_stage_apply(P.RandomMotionBlur(a, k, **kw), build(T, e), None, given)
    assert_same(want, got, atol=_blur_tol(e, k), history=False)


@pytest.mark.parametrize(
    "dtype, k, a",
    [(torch.float64, 3, 0.5), (torch.complex64, 3, 0.5), (torch.complex128, 3, 0.5),
     (torch.int16, 3, 0.5), (torch.uint8, 3, 0.5), (torch.float16, 3, 0.5),
     (torch.float32, 4, 0.5), (torch.float64, 4, 0.5), (torch.float32, 9, 0.5),
     (torch.float32, -3, 0.5)],
)  # fmt: skip
def test_motion_blur_errors_are_the_owners(dtype, k, a):
    raised = []
    for tio, mod in ((owner_tio, owner), (T, P)):
        with pytest.raises(Exception) as err, T.draw_scope("s", pass_index=0, seed=1):
            mod.RandomMotionBlur(a, blur_kernel_size=k)(build(tio, _volume(dtype)))
        raised.append((type(err.value), str(err.value)))
    assert raised[0] == raised[1]


def test_a_zero_kernel_is_refused_by_name():
    with (
        pytest.raises(ValueError, match="needs blur_kernel_size >= 1"),
        T.draw_scope("s", pass_index=0, seed=1),
    ):
        P.RandomMotionBlur(0.5, blur_kernel_size=0)(build(T, _volume()))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16])
def test_zero_motion_leaves_every_dtype_unchanged(dtype):
    e = _volume(dtype)
    want = owner.RandomMotionBlur(0.0, blur_kernel_size=4)(build(owner_tio, e))
    with T.draw_scope("s", pass_index=0, seed=1):
        got = P.RandomMotionBlur(0.0, blur_kernel_size=4)(build(T, e))
    assert_same(want, got)


def test_the_native_direction_is_fixed_for_the_run_and_unit():
    delta = torch.zeros(1, 5, 5, 5)
    delta[0, 2, 2, 2] = 1.0
    blur = P.RandomMotionBlur(1.5, 5)
    outs = []
    for sample, pass_index, seed in (("a", 0, 1), ("b", 1, 1), ("a", 0, 2)):
        with T.draw_scope(sample, pass_index=pass_index, seed=seed):
            s = blur(build(T, {"input": ("scalar", delta)}))
        outs.append(s["input"].data)
    assert torch.equal(outs[0], outs[1]) and not torch.equal(outs[0], outs[2])
    # A delta returns the (transposed) kernel: non-negative, summing to 1, point symmetric.
    w = outs[0][0].double()
    assert float(w.min()) >= 0 and abs(float(w.sum()) - 1) < 1e-6
    assert torch.allclose(w, w.flip(0, 1, 2), atol=1e-7)


def test_each_instance_draws_its_own_direction_and_a_pickle_keeps_it():
    delta = torch.zeros(1, 5, 5, 5)
    delta[0, 2, 2, 2] = 1.0

    def run(t):
        with T.draw_scope("a", pass_index=0, seed=1):
            return t(build(T, {"input": ("scalar", delta)}))["input"].data

    a, b = P.RandomMotionBlur(1.5, 5), P.RandomMotionBlur(1.5, 5)
    assert not torch.equal(run(a), run(b))
    assert torch.equal(run(a), run(pickle.loads(pickle.dumps(a))))


def test_motion_blur_history_is_the_owners():
    want = owner.RandomMotionBlur(0.5, 3, exclude=("target",))(build(owner_tio, _volume()))
    with T.draw_scope("s", pass_index=0, seed=0):
        got = P.RandomMotionBlur(0.5, 3, exclude=("target",))(build(T, _volume()))
    assert history(want) == history(got)


def test_a_misspelt_given_draw_raises():
    with pytest.raises(ValueError, match='has no option "direction_xyz"'):
        native.plane_stage_apply(
            P.RandomMotionBlur(0.5, 3), build(T, _volume()), {"direction_xyz": [1.0, 1.0, 1.0]}
        )
