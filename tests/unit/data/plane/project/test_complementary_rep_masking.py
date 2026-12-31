"""``ComplementaryRepMasking`` against ``data/transforms/complementary_rep_masking.py``: every output
bitwise given the owner's draws (each mode and pattern, every dtype, signed zeros, NaN and inf,
``input_alt``, a depth-1 record's ``slice_index``); native draws keep the owner's budget, ACS and
mode relations, fixed across passes and modes; refusals and history."""

from __future__ import annotations

import pickle
from typing import Any, cast

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.complementary_rep_masking")
SUPPORTED_PATTERNS = twin(__name__, "spectramr.data.rep_mask_patterns").SUPPORTED_PATTERNS
calibration_region = twin(__name__, "spectramr.data.rep_mask_patterns").calibration_region
seeded_generator = twin(__name__, "spectramr.data.rep_mask_patterns").seeded_generator

ZERO = [0, 1, 14, 15]
MODES = ["independent", "complementary", "same", "full_target"]


def _entries(dtype=torch.complex64, h=8, w=16, depth=2, alt=False, special=False):
    g = torch.Generator().manual_seed(0)
    if dtype.is_complex:
        x = torch.complex(*(torch.randn(2, h, w, depth, generator=g) for _ in range(2))).to(dtype)
    else:
        x = (torch.randn(4, h, w, depth, generator=g) * 20).to(dtype)
    x[:, :, ZERO] = 0
    if special:
        x[0, 0, 3, 0] = float("nan")
        x[1, 2, 4, 1] = float("inf")
        x[0, 1, 5, 0] = -0.0
        x[1, 3, 6, 1] = complex(-0.0, -0.0) if dtype.is_complex else -0.0
    e = {"input": ("scalar", x), "target": ("scalar", x.abs().float() + 1)}
    if alt:
        e["input_alt"] = ("scalar", x * 2)
    e["file_id"] = "scan_7"
    return e


def _support(x):
    return (x.abs() > 0).any(dim=1).any(dim=0)


def _draws(entries, slices, *, acceleration, center_fraction, mode, seed, out=None):
    """The owner's draws per slice, recomputed from its generators."""
    support = _support(entries["input"][1])
    fid, draws = entries["file_id"], []
    for s, sid in enumerate(slices):
        keys = (fid, sid, seed)
        if out is not None:  # a 2-D pattern: the owner's M1, second draw and complement order
            m1 = out["mask"].data[0, :, :, s].bool()
            grid = support[:, s][None].expand_as(m1)
            d = {"m1": m1.tolist()}
            if mode == "independent":
                d["again"] = (out["loss_mask"].data[0, :, :, s].bool() & grid).tolist()
            if mode == "complementary" and acceleration > 2:
                n = int((grid & ~m1).sum())
                d["perm2"] = torch.randperm(n, generator=seeded_generator(*keys, "m2")).tolist()
            draws.append(d)
            continue
        sup = support[:, s]
        acs = owner._acs(sup.numel(), center_fraction) & sup
        n = int((sup & ~acs).sum())
        d = {"perm1": torch.randperm(n, generator=seeded_generator(*keys, "m1")).tolist()}
        if mode == "independent":
            d["perm2"] = torch.randperm(n, generator=seeded_generator(*keys, "m2")).tolist()
        elif mode == "complementary" and acceleration > 2:
            m1 = owner._draw(sup, acs, acceleration, seeded_generator(*keys, "m1"))
            rest = int((sup & ~m1).sum())
            d["perm2"] = torch.randperm(rest, generator=seeded_generator(*keys, "m2")).tolist()
        draws.append(d)
    return draws


def _run(entries, slices=(0, 1), **kw):
    kw = {"acceleration": 2.0, "center_fraction": 0.125, "mode": "independent", "seed": 0} | kw
    want = owner.ComplementaryRepMasking(**kw)(build(owner_tio, entries))
    lines = kw.get("pattern", "cartesian_1d") == "cartesian_1d"
    args = {k: kw[k] for k in ("acceleration", "center_fraction", "mode", "seed")}
    draws = _draws(entries, slices, **args, out=None if lines else want)
    got = native.plane_stage_apply(
        P.ComplementaryRepMasking(**kw),  # ty: ignore[invalid-argument-type]
        build(T, entries),
        None,
        {"ComplementaryRepMasking": {"draws": draws}},
    )
    assert_same(want, got, history=False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("r", [1.0, 2.0, 3.0, 4.0])
def test_lines_are_bitwise_the_owners_given_its_draws(mode, r):
    _run(_entries(alt=True), mode=mode, acceleration=r, seed=3)


DTYPES = [torch.complex64, torch.complex128, torch.float32, torch.float64, torch.float16]
DTYPES += [torch.bfloat16, torch.int16, torch.int64, torch.uint8]


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_dtype_is_masked_as_the_owner(dtype):
    _run(_entries(dtype, alt=True), mode="complementary", acceleration=3.0)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32, torch.float64])
def test_signed_zeros_nan_and_inf_are_the_owners(dtype):
    _run(_entries(dtype, special=True), mode="independent")


@pytest.mark.parametrize("pattern", ["radial", "golden_angle", "spiral", "poisson_disk"])
@pytest.mark.parametrize("mode", MODES)
def test_grids_are_bitwise_the_owners_given_its_masks(pattern, mode):
    _run(_entries(h=32, w=32), mode=mode, acceleration=4.0, pattern=pattern, center_fraction=0.1)


@pytest.mark.parametrize("pattern", ["radial", "spiral", "poisson_disk"])
@pytest.mark.parametrize("r", [8.0, 16.0])
@pytest.mark.parametrize("mode", ["same", "full_target"])
def test_grids_at_the_arms_rates_are_bitwise_the_owners(pattern, r, mode):
    _run(_entries(h=64, w=64), mode=mode, acceleration=r, pattern=pattern, center_fraction=0.094)


def test_a_slice_record_draws_with_its_slice_index():
    entries = _entries(depth=1)
    entries["slice_index"] = torch.tensor(5)
    _run(entries, slices=(5,), mode="complementary", acceleration=4.0)


def _native(entries, pass_index=0, **kw):
    kw = {"acceleration": 4.0, "center_fraction": 0.125} | kw
    with T.draw_scope("s", pass_index=pass_index, seed=1):
        return P.ComplementaryRepMasking(**kw)(build(T, entries))  # ty: ignore[invalid-argument-type]


def test_native_lines_keep_the_budget_and_acs_and_are_fixed_across_passes_and_modes():
    e = _entries(w=64)
    e["input"][1][:, :, 40:] = 0
    support = _support(e["input"][1])
    first = _native(e, mode="independent")["mask"].data
    for mode in MODES:
        for p in (0, 3):
            out = _native(e, pass_index=p, mode=mode)
            m1, m2 = out["mask"].data[0].bool(), out["loss_mask"].data[0].bool()
            assert torch.equal(out["mask"].data, first)
            for s in range(2):
                sup, a, b = support[:, s], m1[0, :, s], m2[0, :, s]
                acs = owner._acs(64, 0.125) & sup
                assert int(a.sum()) == round(int(sup.sum()) / 4.0) and bool(a[acs].all())
                assert not bool((a & ~sup).any()) and bool(b[~sup].all())
                if mode == "same":
                    assert torch.equal(a | ~sup, b)
                if mode == "full_target":
                    assert bool(b.all())
                if mode == "complementary":
                    assert not bool((a & b & ~acs).any())
                    assert int((b & sup).sum()) == int(a.sum())
    other = _native(e, mode="independent", seed=1)["mask"].data
    assert not torch.equal(other, first)


def test_every_pattern_the_owner_draws_is_a_rust_pattern():
    for pattern in SUPPORTED_PATTERNS:
        out = _native(_entries(h=32, w=32), mode="same", pattern=pattern, center_fraction=0.1)
        assert out["mask"].data.shape == (1, 32, 32, 2), pattern


@pytest.mark.parametrize("pattern", ["radial", "spiral", "poisson_disk"])
def test_native_grids_meet_the_owners_budget(pattern):
    e = _entries(h=32, w=32)
    out = _native(e, mode="independent", pattern=pattern, center_fraction=0.1)
    support = _support(e["input"][1])
    for s in range(2):
        m1 = out["mask"].data[0, :, :, s].bool()
        grid = support[:, s][None].expand_as(m1)
        calib = calibration_region(32, 32, 0.1) & grid
        achieved = int(grid.sum()) / int(m1.sum())
        assert abs(achieved / 4.0 - 1) <= 0.05 and bool(m1[calib].all())
        assert not bool((m1 & ~grid).any())


@pytest.mark.parametrize("r", [2.0, 3.0, 4.0])
def test_equispaced_lines_are_r_apart_inside_the_acquired_window(r):
    """No torchio twin drew this pattern; the rule is stated here."""
    e = _entries(h=8, w=256, depth=1)
    window = range(30, 225)  # M4Raw T1/T2
    e["input"][1][:, :, [c for c in range(256) if c not in window]] = 0
    acs = range(116, 140)
    out = _native(e, mode="same", pattern="equispaced", acceleration=r, center_fraction=0.094)
    mask = out["mask"].data[0, :, :, 0]
    assert torch.equal(mask, mask[:1].expand_as(mask))
    kept = mask[0].nonzero().flatten().tolist()
    assert kept == [c for c in window if c in acs or c % r == 0]
    assert out["realised_acceleration"].item() == pytest.approx(195 / len(kept))
    assert torch.equal(out["input"].data, e["input"][1] * out["mask"].data)
    outside = torch.tensor([c not in window for c in range(256)])
    assert torch.equal(out["loss_mask"].data[0, 0, :, 0].bool(), mask[0].bool() | outside)


def test_equispaced_refuses_what_it_cannot_sample():
    for kw, said in (
        ({"mode": "independent"}, "no second draw"),
        ({"mode": "same", "acceleration": 2.5}, "integer acceleration"),
    ):
        with pytest.raises(ValueError, match=said):
            P.ComplementaryRepMasking(pattern="equispaced", **kw)
    e = _entries(h=8, w=256, depth=1)
    e["input"][1][:, :, 1::2] = 0
    with pytest.raises(ValueError, match="already undersampled"):
        _native(e, mode="same", pattern="equispaced")


_PF: dict[str, Any] = {"mode": "same", "acceleration": 1.0, "center_fraction": 0.094}


def _block(fraction=0.75, side="positive"):
    return {"name": "partial_fourier", "fraction": fraction, "side": side}


@pytest.mark.parametrize(
    ("side", "fraction", "lines"),
    [("positive", 0.75, range(79, 225)), ("negative", 0.75, range(30, 176)),
     ("positive", 0.625, range(103, 225))],
)  # fmt: skip
def test_partial_fourier_keeps_one_run_of_the_acquired_lines(side, fraction, lines):
    e = _entries(h=8, w=256, depth=1)
    window = range(30, 225)  # M4Raw T1/T2, centre line 128
    e["input"][1][:, :, [c for c in range(256) if c not in window]] = 0
    out = _native(e, **_PF, pattern=_block(fraction, side))
    mask = out["mask"].data[0, :, :, 0]
    assert torch.equal(mask, mask[:1].expand_as(mask))
    assert mask[0].nonzero().flatten().tolist() == list(lines)
    assert out["realised_acceleration"].item() == pytest.approx(195 / len(lines))
    assert torch.equal(out["input"].data, e["input"][1] * out["mask"].data)


def test_partial_fourier_masks_the_measured_repetition_and_not_its_reference():
    e = _entries(h=8, w=256, depth=1)
    e["input"][1][..., :30, :] = 0
    e["input"][1][..., 225:, :] = 0
    reference = torch.ones_like(e["input"][1])  # M4Raw's repetition average, on every line
    e["kspace"] = ("scalar", reference.clone())
    e["measured_kspace"] = ("scalar", e["input"][1].clone())
    out = _native(e, **_PF, pattern=_block())
    assert out["mask"].data[0, 0, :, 0].nonzero().flatten().tolist() == list(range(79, 225))
    assert torch.equal(out["input"].data, e["input"][1] * out["mask"].data)
    assert torch.equal(out["measured_kspace"].data, out["input"].data)
    assert torch.equal(out["kspace"].data, reference)


def test_partial_fourier_refuses_what_it_cannot_sample():
    for kw, said in (
        ({"pattern": "partial_fourier"}, "the block"),
        ({"pattern": {"name": "partial_fourier", "fraction": 0.75}}, "side"),
        ({"pattern": {**_block(), "name": "equispaced"}}, "only partial_fourier takes a block"),
        ({"pattern": _block(0.4)}, "0.5"),
        ({"pattern": _block(1.0)}, "leaves no line out"),
        ({"pattern": _block(side="left")}, "left"),
        ({"pattern": _block(), "acceleration": 2.0}, "acceleration 1"),
        ({"pattern": _block(), "mode": "independent"}, "no second draw"),
    ):
        with pytest.raises(ValueError, match=said):
            P.ComplementaryRepMasking(**cast(dict[str, Any], {**_PF, **kw}))


def test_a_library_that_does_not_read_the_block_is_refused_by_name(monkeypatch):
    """Planted: an older build takes any block in its check and fails on it in the loader."""
    from types import SimpleNamespace

    from spectramr.core.native_extension import installed_solvers
    from spectramr.data.plane.project import complementary_rep_masking as module

    older = SimpleNamespace(plane_project_check=lambda *_: None)
    monkeypatch.setattr(module, "native", older)
    with pytest.raises(ValueError, match=r"partial_fourier.*needs a newer build") as refused:
        P.ComplementaryRepMasking(**_PF, pattern=_block())
    assert installed_solvers() in str(refused.value)
    P.ComplementaryRepMasking(**_PF, pattern="equispaced")  # a name is not asked about


def test_refusals_are_the_owners():
    for kw in ({"mode": "x"}, {"acceleration": 0.5}, {"center_fraction": 1.0}, {"pattern": "nope"}):
        with pytest.raises((ValueError, KeyError)) as want:
            owner.ComplementaryRepMasking(**kw)
        with pytest.raises(want.type) as got:
            P.ComplementaryRepMasking(**kw)  # ty: ignore[invalid-argument-type]
        assert str(got.value) == str(want.value)
    no_id = _entries()
    del no_id["file_id"]
    full = _entries()
    for entries, kw in ((no_id, {}), (full, {"center_fraction": 0.9, "acceleration": 2.0})):
        with pytest.raises(ValueError) as want:
            owner.ComplementaryRepMasking(**kw)(build(owner_tio, entries))
        with pytest.raises(ValueError) as got:
            _native(entries, **kw)
        assert str(got.value) == str(want.value)


def test_the_shell_pickles():
    t = P.ComplementaryRepMasking(acceleration=3.0, mode="same", pattern="radial")
    back = pickle.loads(pickle.dumps(t))
    assert (back.acceleration, back.mode, back.pattern) == (3.0, "same", t.pattern)


@pytest.mark.parametrize("pattern", ["cartesian_1d", "radial"])
def test_history_is_the_owners(pattern):
    kw = {"acceleration": 2.0, "center_fraction": 0.125, "mode": "same", "pattern": pattern}
    want = owner.ComplementaryRepMasking(**kw)(build(owner_tio, _entries(h=32, w=32)))
    got = _native(_entries(h=32, w=32), **kw)
    assert history(want) == history(got)
