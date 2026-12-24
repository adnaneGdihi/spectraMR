"""``RandomB0Distortion`` against ``data/transforms/realistic_degradations.py``: bitwise given the
owner's field (float32, complex64, labels), errors as the owner's. Given the owner's draws the
field is the owner's shape in voxels with peak ``|2u - 1| max_displacement``: spectramr_io does not
reproduce the owner's use of a ``std = 100`` "Hz" field as voxels (owner ruling 2026-12-12,
``transforms/project/b0_distortion.rs``). Native draws by distribution."""

from __future__ import annotations

import math

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.realistic_degradations")


def _entries(dtype=torch.float32, shape=(2, 20, 14, 3)):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(*shape, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, x.flip(1))
    x = (x * 5).to(dtype)
    return {
        "input": ("scalar", x),
        "target": ("scalar", x * 2),
        "mask": ("label", (x.real[:1] > 0).float()),
    }


def _owner(monkeypatch, e, **kw):
    """The owner's output, its field ``b0 * strength`` and its draws (normals, uniform)."""
    def run(owner, owner_tio):
        with pytest.MonkeyPatch.context() as monkeypatch:
            rec, rand, randn = {}, torch.rand, torch.randn
            gen = owner.B0MapSimulator.generate_smooth_b0

            def smooth(*a, **k):
                rec["b0"] = gen(*a, **k)
                return rec["b0"]

            monkeypatch.setattr(owner.B0MapSimulator, "generate_smooth_b0", staticmethod(smooth))
            monkeypatch.setattr(
                torch, "rand", lambda *a, **k: rec.__setitem__("u", rand(*a, **k)) or rec["u"]
            )
            monkeypatch.setattr(
                torch, "randn", lambda *a, **k: rec.__setitem__("n", randn(*a, **k)) or rec["n"]
            )
            t = owner.RandomB0Distortion(p=1.0, **kw)
            torch.manual_seed(0)
            out = t(build(owner_tio, e))
            monkeypatch.undo()
            strength = (rec["u"] * 2 - 1) * t.max_displacement
            return out, {"field": rec["b0"] * strength}, {"noise": rec["n"], "u": float(rec["u"])}

    return twin_run(run, owner, owner_tio)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("kw", [{}, {"exclude": ("target",)}, {"max_displacement": 0.05}])
def test_the_warp_is_bitwise_the_owners_given_its_field(dtype, kw, monkeypatch):
    e = _entries(dtype)
    want, field, _ = _owner(monkeypatch, e, **kw)
    port = P.RandomB0Distortion(p=1.0, **kw)
    got = native.plane_stage_apply(port, build(T, e), None, {"RandomB0Distortion": field})
    assert_same(want, got, history=False)


def test_the_field_from_the_owners_draws_is_within_its_rounding(monkeypatch):
    # The owner's field rescaled to peak |2u - 1| md is the field its draws give on the plane. A
    # W-ramp image moves by exactly the displacement; the two fields differ only by the float32
    # rounding of their centring and scale, (log2(H W) + 4) eps32 of their largest value, and each
    # side rounds its output once more (eps32 max|x| each).
    md = 0.02
    x = torch.arange(20, dtype=torch.float32).view(1, 20, 1, 1).expand(1, 20, 14, 3).contiguous()
    e = {"input": ("scalar", x * 0.25)}
    _, field, draws = _owner(monkeypatch, e, max_displacement=md)
    owners = field["field"]
    peak = abs(2 * draws["u"] - 1) * md
    voxels = {"field": owners / owners.abs().max() * peak}
    stage = P.RandomB0Distortion(p=1.0, max_displacement=md)
    want = native.plane_stage_apply(stage, build(T, e), None, {"RandomB0Distortion": voxels})
    got = native.plane_stage_apply(stage, build(T, e), None, {"RandomB0Distortion": draws})
    slope, top = 0.25, float(x.max()) * 0.25
    bound = (math.log2(20 * 14) + 4) * 2.0**-23 * peak * slope
    bound += 2 * 2.0**-23 * top
    assert_same(want, got, atol={"input": bound}, history=False)
    assert float((got["input"].data - e["input"][1]).abs().max()) <= peak * slope + bound


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_signed_integer_images_raise_as_the_owner(dtype):
    raised = []
    for tio, mod in ((owner_tio, owner), (T, P)):
        torch.manual_seed(0)
        with pytest.raises(Exception) as err, T.draw_scope("s", pass_index=0, seed=1):
            mod.RandomB0Distortion(p=1.0)(build(tio, _entries(dtype)))
        raised.append((type(err.value), str(err.value)))
    assert raised[0] == raised[1]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float16, torch.complex128, torch.uint8])
def test_other_dtypes_are_refused_by_name(dtype):
    with (
        pytest.raises(TypeError, match="RandomB0Distortion on the plane warps float32"),
        T.draw_scope("s", pass_index=0, seed=1),
    ):
        P.RandomB0Distortion(p=1.0)(build(T, _entries(dtype)))


def test_an_empty_axis_raises_as_the_owner():
    e = {"input": ("scalar", torch.rand(1, 0, 4, 2))}
    raised = []
    for tio, mod in ((owner_tio, owner), (T, P)):
        torch.manual_seed(0)
        with pytest.raises(Exception) as err, T.draw_scope("s", pass_index=0, seed=1):
            mod.RandomB0Distortion(p=1.0)(build(tio, e))
        raised.append((type(err.value), str(err.value)))
    assert raised[0] == raised[1]


def test_history_is_the_owners():
    torch.manual_seed(0)
    want = owner.RandomB0Distortion(p=1.0)(build(owner_tio, _entries()))
    with T.draw_scope("s", pass_index=0, seed=0):
        got = P.RandomB0Distortion(p=1.0)(build(T, _entries()))
    assert history(want) == history(got)


def test_native_draws_follow_the_scope_and_the_strength_law():
    md = 2.0
    x = torch.arange(20, dtype=torch.float32).view(1, 20, 1, 1).expand(1, 20, 14, 1).contiguous()

    def peak(out):
        # Columns 2..17 never pull past the border when |d| <= 2: there the ramp moves by d itself.
        return float((out["input"].data - x)[0, 2:-2, :, 0].double().abs().max())

    peaks = []
    for k in range(200):
        with T.draw_scope(f"s{k}", pass_index=0, seed=5):
            peaks.append(peak(P.RandomB0Distortion(md, p=1.0)(build(T, {"input": ("scalar", x)}))))
    with T.draw_scope("s0", pass_index=0, seed=5):
        assert peak(P.RandomB0Distortion(md, p=1.0)(build(T, {"input": ("scalar", x)}))) == peaks[0]
    # |d| <= md everywhere, and the field's peak is |2u - 1| md with mean md / 2; the window sees
    # the peak in most draws (measured 0.51 over these 200).
    assert max(peaks) <= md * (1 + 1e-6), max(peaks)
    mean = sum(peaks) / len(peaks) / md
    assert abs(mean - 0.5) < 0.1, mean


def test_a_misspelt_given_draw_raises():
    with pytest.raises(ValueError, match='has no option "field_hz"'):
        native.plane_stage_apply(
            P.RandomB0Distortion(p=1.0), build(T, _entries()), {"field_hz": [0.0]}
        )


def test_a_subject_draws_one_field_for_every_image_it_warps():
    # Two copies of the same scan get the same warp, so they stay registered.
    vol = torch.rand(1, 16, 16, 2)
    subject = build(
        T,
        {"image": ("scalar", vol), "input": ("scalar", vol), "target": ("scalar", vol)},
    )
    with T.draw_scope("s", pass_index=0, seed=1):
        out = P.RandomB0Distortion(max_displacement=2.0, p=1.0)(subject)
    assert torch.equal(out["image"].data, out["input"].data)
    assert torch.equal(out["input"].data, out["target"].data)
    assert not torch.equal(out["input"].data, vol)
