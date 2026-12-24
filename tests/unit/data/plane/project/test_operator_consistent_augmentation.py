"""``OperatorConsistentAugmentation`` against ``data/transforms/operator_consistent_augmentation.py``
with the owner's element and noise injected: the k-space within ``FFT_RTOL`` of its peak, the maps
and the record bitwise, the magnitude maps bitwise from complex64 and within ``ABS128_RTOL`` from
complex128; refusals are the owner's; native draws are fixed per sample."""

from __future__ import annotations

from functools import partial

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T
from tests.utils.per_sample_seed import per_sample_generator

# run_seed=0 draws what an unseeded stage drew.
_Augment = partial(P.OperatorConsistentAugmentation, run_seed=0)

owner = twin(__name__, "spectramr.data.transforms.operator_consistent_augmentation")

#: Of the k-space peak: the FFT pair, the SENSE divide and the noise mix in float32.
FFT_RTOL = 1e-6
#: Of the peak: one float16 rounding of the output (the computation is float32 on both sides).
HALF_RTOL = 1e-3
#: Of the peak: torch's vectorised complex128 ``abs`` (sqrt of squares) against ``hypot``, 1 ulp.
ABS128_RTOL = 4 * torch.finfo(torch.float64).eps


def _entries(shape=(4, 7, 5, 2), kdtype=torch.float32, mdtype=torch.complex64, fid="f1") -> dict:
    c, w, h, d = shape
    g = torch.Generator().manual_seed(0)
    k = torch.randn(2 * c, w, h, d, generator=g, dtype=torch.float64)
    k[:, 1] = 0.0  # an unacquired line: the support mask keeps it empty
    maps = torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))
    maps[:, 0] = 0.0  # no coil support: the SENSE floor clamps there
    return {
        "kspace": ("scalar", k.to(kdtype)),
        "sensitivity_complex": ("scalar", maps.to(mdtype)),
        "sensitivity": ("scalar", maps.abs()),
        "mask": ("label", torch.ones(1, w, h, d)),
        "file_id": fid,
        "slice_index": 0,
    }


def _owner_draws(t, subject) -> dict:
    """The owner's element and each key's ``(D, PE, RO, C)`` normals, drawn as the owner draws."""
    el = t.draw_element(subject, 0)
    c2, w, h, d = subject[t.source_key].data.shape
    pe, ro = (w, h) if t.pe_axis == "W" else (h, w)
    noise = {}
    for key in t.kspace_keys:
        gen = per_sample_generator(
            subject, owner.AUGMENTATION_NAME, run_seed=t.run_seed, salt=("noise", key, 0)
        )
        size = (d, pe, ro, c2 // 2)
        real = torch.randn(size, generator=gen, dtype=torch.float64)
        imag = torch.randn(size, generator=gen, dtype=torch.float64)
        noise[key] = torch.view_as_real(torch.complex(real, imag) / (2.0**0.5)).numpy()
    draws = {"element": (el.group.value, el.shift), "noise": noise}
    return {"OperatorConsistentAugmentation": draws}


def _owner_run(kw: dict, entries: dict):
    """The owner's output, its draws and its k-space keys."""

    def run(owner, owner_tio):
        t = owner.OperatorConsistentAugmentation(**kw)
        subject = build(owner_tio, entries)
        given = _owner_draws(t, subject)
        return t(subject), given, list(t.kspace_keys)

    return twin_run(run, owner, owner_tio)


def _parity(kw: dict, entries: dict, rtol: float = FFT_RTOL) -> None:
    want, given, kspace_keys = _owner_run(kw, entries)
    got = native.plane_stage_apply(
        _Augment(**kw), build(T, entries), None, given
    )
    atol = {k: rtol * float(want[k].data.abs().max()) for k in kspace_keys}
    mag = want["sensitivity"].data
    if entries["sensitivity_complex"][1].dtype == torch.complex128:
        atol["sensitivity"] = ABS128_RTOL * float(mag.abs().max())
    assert_same(want, got, atol=atol, history=False)


@pytest.mark.parametrize("pe_axis", ["W", "H"])
@pytest.mark.parametrize("group", ["flip_pe", "flip_ro", "shift"])
def test_resimulation_is_the_owners_given_its_draws(pe_axis: str, group: str) -> None:
    kw = {"groups": [group], "sigma": 2.5, "pe_axis": pe_axis, "run_seed": 3, "max_shift": 2}
    _parity(kw, _entries())


@pytest.mark.parametrize("pe_axis", ["W", "H"])
def test_rot90_on_a_square_grid_is_the_owners(pe_axis: str) -> None:
    kw = {"groups": ["rot90"], "sigma": 1.0, "pe_axis": pe_axis, "run_seed": 4}
    _parity(kw, _entries((4, 6, 6, 1)))


@pytest.mark.parametrize(
    ("kdtype", "mdtype"),
    [
        (torch.float64, torch.complex128),
        (torch.float32, torch.complex128),
        (torch.float64, torch.complex64),
    ],
)
def test_precision_follows_torch_promotion(kdtype, mdtype) -> None:
    kw = {"groups": ["flip_pe", "shift"], "sigma": 0.7, "pe_axis": "W", "run_seed": 5}
    _parity(kw, _entries(kdtype=kdtype, mdtype=mdtype))


def test_float16_kspace_is_computed_in_float32_and_rounded_once() -> None:
    kw = {"groups": ["flip_ro"], "sigma": 0.7, "pe_axis": "H", "run_seed": 6}
    _parity(kw, _entries(kdtype=torch.float16), rtol=HALF_RTOL)


def test_two_keys_share_the_element_and_draw_their_own_noise() -> None:
    e = _entries()
    e["kspace_b"] = ("scalar", e["kspace"][1].clone() * 0.5)
    kw = {
        "groups": ["flip_pe"],
        "sigma": 1.0,
        "pe_axis": "W",
        "kspace_keys": ("kspace", "kspace_b"),
        "run_seed": 7,
    }
    _parity(kw, e)


def test_history_is_the_owners() -> None:
    kw = {"groups": ["flip_pe", "shift"], "sigma": 1.0, "pe_axis": "W", "run_seed": 2}
    want = owner.OperatorConsistentAugmentation(**kw)(build(owner_tio, _entries()))
    with T.draw_scope("f1", pass_index=0, seed=1):
        got = _Augment(**kw)(build(T, _entries()))
    assert history(got) == history(want)


def test_native_draws_are_fixed_per_sample_and_differ_between_samples() -> None:
    kw = {"groups": ["flip_pe", "flip_ro", "shift"], "sigma": 1.0, "pe_axis": "W", "run_seed": 2}
    outs = []
    for fid, p in (("a", 0), ("a", 1), ("b", 0)):
        with T.draw_scope("s", pass_index=p, seed=1):
            out = _Augment(**kw)(build(T, _entries(fid=fid)))
        outs.append(out["kspace"].data)
    assert torch.equal(outs[0], outs[1]) and not torch.equal(outs[0], outs[2])


def test_a_draw_outside_a_draw_scope_raises() -> None:
    t = _Augment(["shift"], sigma=1.0, pe_axis="W")
    with pytest.raises(RuntimeError, match="draw_scope"):
        t(build(T, _entries()))


@pytest.mark.parametrize(
    "bad",
    [
        {"groups": []},
        {"groups": ["nope"]},
        {"groups": ["shift"], "max_shift": 0},
        {"sigma": 0.0},
        {"pe_axis": "X"},
        {"source_key": "zz"},
    ],
)
def test_bad_options_raise_the_owners_error(bad: dict) -> None:
    kw = {"groups": ["flip_pe"], "sigma": 1.0, "pe_axis": "W", **bad}
    with pytest.raises(ValueError) as want:
        owner.OperatorConsistentAugmentation(**kw)
    with pytest.raises(ValueError) as got:
        _Augment(**kw)
    assert str(got.value) == str(want.value)


def test_a_noise_sampler_subclass_is_refused_by_name() -> None:
    class Mine(M4RawNoiseSampler):
        pass

    with pytest.raises(TypeError, match="Mine"):
        _Augment(["flip_pe"], Mine(), sigma=1.0, pe_axis="W")


def _stray(e):
    e["input"] = ("scalar", torch.ones(1, 7, 5, 2))
    return e


def _complex_kspace(e):
    e["kspace"] = ("scalar", torch.complex(e["kspace"][1][:4], e["kspace"][1][4:]))
    return e


def _real_maps(e):
    e["sensitivity_complex"] = ("scalar", torch.ones(4, 7, 5, 2))
    return e


@pytest.mark.parametrize(
    ("groups", "edit"),
    [
        (["flip_pe"], lambda e: _entries((3, 7, 5, 2))),
        (["rot90"], lambda e: e),
        (["flip_pe"], _stray),
        (["flip_pe"], _complex_kspace),
        (["flip_pe"], _real_maps),
        (["flip_pe"], lambda e: {k: v for k, v in e.items() if k != "sensitivity_complex"}),
    ],
    ids=["coils", "rot90", "stray", "complex_kspace", "real_maps", "no_maps"],
)
def test_apply_errors_are_the_owners(groups, edit) -> None:
    kw = {"groups": groups, "sigma": 1.0, "pe_axis": "W"}
    e = edit(_entries())
    with pytest.raises((ValueError, RuntimeError)) as want:
        owner.OperatorConsistentAugmentation(**kw)(build(owner_tio, e))
    with T.draw_scope("f1", seed=1), pytest.raises(type(want.value)) as got:
        _Augment(**kw)(build(T, e))
    assert str(got.value) == str(want.value)
