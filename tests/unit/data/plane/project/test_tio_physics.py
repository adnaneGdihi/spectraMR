"""``PhysicsInformedMasking`` against ``data/transforms/tio_physics.py``: every output bitwise
given the owner's mask (each pattern, both line axes, float32/float64, with no, a real or a
complex target, ``kspace_raw`` first); the native mask's band, budget, realised acceleration and
per-shape cache; pass-through, refusals, history and the applied record."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio, recorded
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.tio_physics")

SHAPE = (12, 10, 2)
PATTERNS = [None, "variable_density_1d", "sle_kappa"]
AXES = [{"mask_direction": "y"}, {"mask_direction": "phase", "phase_encode_axis": -1}]


def _entries(target=None, dtype=torch.float32, key="kspace", coils=2):
    g = torch.Generator().manual_seed(0)
    e = {key: ("scalar", torch.randn(2 * coils, *SHAPE, generator=g, dtype=dtype))}
    e["input"] = ("scalar", torch.rand(1, *SHAPE, generator=g))
    if target == "complex":
        re, im = (torch.randn(coils, *SHAPE, generator=g, dtype=dtype) for _ in range(2))
        e["target"] = ("scalar", torch.complex(re, im))
    elif target == "real":
        e["target"] = ("scalar", torch.rand(1, *SHAPE, generator=g))
    e["name"] = "s0"
    return e


def _pair(entries, **kw):
    """The owner's output and the plane's given the owner's mask."""
    o = owner.PhysicsInformedMasking(**kw)
    mask = o._generate_mask(SHAPE[0], SHAPE[1])
    want = o(build(owner_tio, entries))
    got = native.plane_stage_apply(
        P.PhysicsInformedMasking(**kw),
        build(T, entries),
        None,
        {"PhysicsInformedMasking": {"mask": mask.flatten().float().tolist()}},
    )
    return want, got


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("target", [None, "real", "complex"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_given_the_owners_mask_every_output_is_the_owners_bitwise(pattern, axis, target, dtype):
    want, got = _pair(_entries(target, dtype), sampling_pattern=pattern, **axis)
    want.applied_transforms.clear()
    assert_same(want, got, history=False)


def test_kspace_raw_is_read_before_kspace():
    entries = _entries("real")
    entries["kspace_raw"] = ("scalar", -entries["kspace"][1][:, :, :, :])
    want, got = _pair(entries, mask_direction="x")
    want.applied_transforms.clear()
    assert_same(want, got, history=False)


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("r, cf", [(4, 0.08), (2, 0.25), (3, 0.0)])
def test_the_native_mask_has_the_owners_band_budget_and_realised_acceleration(pattern, axis, r, cf):
    kw = dict(acceleration=r, center_fraction=cf, sampling_pattern=pattern, **axis)
    o, port = owner.PhysicsInformedMasking(**kw), P.PhysicsInformedMasking(**kw)
    want = o._generate_mask(SHAPE[0], SHAPE[1])
    got = port(build(T, _entries()))["mask"].data[0, :, :, 0]
    again = port(build(T, _entries()))["mask"].data[0, :, :, 0]
    assert torch.equal(got, again)
    assert got.sum() == want.sum()
    rows = o.line_axis == "y"
    n = SHAPE[0] if rows else SHAPE[1]
    k = int(n * cf)
    band = slice(max(0, n // 2 - k // 2), min(n, n // 2 + k // 2))
    assert bool((got[band] if rows else got[:, band]).all())
    assert port.realised_acceleration(*SHAPE[:2]) == o.realised_acceleration(*SHAPE[:2])
    out = port(build(T, _entries()))
    assert out["realised_acceleration"].item() == pytest.approx(o._realised_cache[SHAPE[:2]])


def test_a_budget_above_the_pool_takes_every_line_or_raises_as_the_owner():
    kw = {"acceleration": 0.5, "mask_direction": "y"}
    assert bool(P.PhysicsInformedMasking(**kw)(build(T, _entries()))["mask"].data.all())
    vd = dict(kw, sampling_pattern="variable_density_1d")
    with pytest.raises(RuntimeError, match="cannot sample"):
        owner.PhysicsInformedMasking(**vd)(build(owner_tio, _entries()))
    with pytest.raises(RuntimeError, match="cannot sample"):
        P.PhysicsInformedMasking(**vd)(build(T, _entries()))


def test_no_kspace_passes_through_and_history_is_the_owners():
    entries = {"input": ("scalar", torch.rand(1, *SHAPE)), "name": "s0"}
    want = owner.PhysicsInformedMasking(mask_direction="y")(build(owner_tio, entries))
    got = P.PhysicsInformedMasking(mask_direction="y")(build(T, recorded(want, entries, "input")))
    assert_same(want, got)
    full = P.PhysicsInformedMasking(mask_direction="y")(build(T, _entries()))
    ref = owner.PhysicsInformedMasking(mask_direction="y")(build(owner_tio, _entries()))
    assert full.applied_transforms == ref.applied_transforms


@pytest.mark.parametrize("pattern", PATTERNS)
def test_the_applied_record_is_the_owners(pattern):
    kw = {"sampling_pattern": pattern, "mask_direction": "phase", "phase_encode_axis": -2}
    o, port = owner.PhysicsInformedMasking(**kw), P.PhysicsInformedMasking(**kw)
    before = port.applied_record()
    # The frozen owner predates the record of which k-space is masked.
    masks = {"masks": "measured_kspace where the item serves it, else kspace_raw, else kspace"}
    assert before == o.applied_record() | masks
    o.realised_acceleration(*SHAPE[:2])
    port.realised_acceleration(*SHAPE[:2])
    want, got = o.applied_record() | masks, port.applied_record()
    if pattern == "sle_kappa":
        assert got.pop("sle_shots").startswith(f"{SHAPE[0]}x{SHAPE[1]}: ")
        want.pop("sle_shots")
    assert want == got


def _raises_alike(entries, **kw):
    with pytest.raises(Exception) as w:
        owner.PhysicsInformedMasking(**kw)(build(owner_tio, entries))
    with pytest.raises(type(w.value)) as g:
        P.PhysicsInformedMasking(**kw)(build(T, entries))
    return str(w.value), str(g.value)


def test_errors_are_the_owners():
    odd = {"kspace": ("scalar", torch.randn(3, *SHAPE)), "name": "s0"}
    want, got = _raises_alike(odd, mask_direction="y")
    assert want == got
    cplx = {"kspace": ("scalar", torch.randn(2, *SHAPE, dtype=torch.complex64)), "name": "s0"}
    want, got = _raises_alike(cplx, mask_direction="y")
    assert want.startswith("Failed to convert to complex format") and got.startswith(want[:36])
    for kw in ({}, {"mask_direction": "y", "sampling_pattern": "radial"}):
        with pytest.raises(ValueError) as w:
            owner.PhysicsInformedMasking(**kw)
        with pytest.raises(ValueError, match=None) as g:
            P.PhysicsInformedMasking(**kw)
        # The frozen owner predates `equispaced`.
        assert str(w.value) == str(g.value).replace(", equispaced", "")
    with pytest.raises(ValueError, match="line_axis"):
        native.LoaderMaskCore(4.0, 0.08, "z", "random_cartesian", 0)
    with pytest.raises(ValueError, match="loader sampling pattern"):
        native.LoaderMaskCore(4.0, 0.08, "y", "spiral", 0)


def test_a_pickled_shell_masks_as_the_original():
    import pickle

    port = P.PhysicsInformedMasking(mask_direction="x", sampling_pattern="variable_density_1d")
    want = port(build(T, _entries()))
    clone = pickle.loads(pickle.dumps(port))
    got = clone(build(T, _entries()))
    from tests.unit.data.plane._digest import digest

    assert digest([want]) == digest([got])


# --- equispaced: the plane only, no torchio twin ever drew it ---

ACS = range(116, 140)


def _m4raw(window, axis=-1):
    """``(2C, 256, 16)`` or ``(2C, 16, 256)`` k-space, zero outside the acquired ``window``."""
    x = torch.randn(4, 16, 256, 1, generator=torch.Generator().manual_seed(1))
    x[:, :, [c for c in range(256) if c not in window]] = 0
    return {"kspace": ("scalar", x if axis == -1 else x.transpose(1, 2)), "name": "s0"}


def _lattice(r, axis=-1, **kw):
    return P.PhysicsInformedMasking(
        acceleration=r, center_fraction=0.094, sampling_pattern="equispaced",
        mask_direction="phase", phase_encode_axis=axis, **kw,
    )  # fmt: skip


@pytest.mark.parametrize("axis", [-1, -2])
@pytest.mark.parametrize("r", [2, 3, 4])
def test_equispaced_lines_are_r_apart_inside_the_acquired_window(r, axis):
    from spectramr.core.acquired_lines import acquired_lines

    stage = _lattice(r, axis)
    for window in (range(30, 225), range(29, 227)):  # T1/T2 and FLAIR
        entries = _m4raw(window, axis)
        out = stage(build(T, entries))
        mask = out["mask"].data[0, :, :, 0]
        lines = mask[0] if axis == -1 else mask[:, 0]
        assert torch.equal(mask, (lines[None] if axis == -1 else lines[:, None]).expand_as(mask))
        kept = lines.nonzero().flatten().tolist()
        acquired = acquired_lines(entries["kspace"][1][None, ..., 0], axis)[0]
        assert not bool((lines.bool() & ~acquired).any())
        assert set(ACS) <= set(kept)
        assert {k for k in kept if k not in ACS} == {
            k for k in window if k % r == 0 and k not in ACS
        }
        want = len(window) / len(kept)
        assert out["realised_acceleration"].item() == pytest.approx(want)
        assert 1 < want < r


def test_equispaced_refuses_what_it_cannot_sample():
    with pytest.raises(ValueError, match="integer acceleration"):
        _lattice(2.5)
    with pytest.raises(ValueError, match="already undersampled"):
        _lattice(2)(build(T, _m4raw(range(0, 256, 2))))
    with pytest.raises(ValueError, match="outside the acquired lines"):
        _lattice(2)(build(T, _m4raw(range(130, 256))))


def test_the_equispaced_record_states_the_lattice():
    record = _lattice(2).applied_record()
    assert record["pattern"] == "every_rth_line_from_line_0_inside_the_acquired_window"
    assert record["acceleration_applies_to"].startswith("acquired_lines")
    assert (record["mask_seed"], record["lines_along"]) == ("none (no draw)", "phase_encode")
