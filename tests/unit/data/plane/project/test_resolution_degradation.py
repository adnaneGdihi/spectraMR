"""``ResolutionDegradation`` against ``data/transforms/resolution_degradation.py`` given the owner's
drawn indices (recorded at ``torch.randint``): the low-pass to FFT rounding (2e-6 float32,
1e-12 float64, as ``KSpaceTruncation``), the slice profile at its own bound, a full window
bitwise, stamp, history and errors; native draws by distribution."""

from __future__ import annotations

from functools import partial

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T

# run_seed=0 draws what an unseeded stage drew.
_Resolution = partial(P.ResolutionDegradation, run_seed=0)

owner = twin(__name__, "spectramr.data.transforms.resolution_degradation")


def _entries(dtype=torch.float32, fid="scan_1"):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 9, 8, 5, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, x.flip(1))
    x = x.to(dtype)
    e = {
        "input": ("scalar", x),
        "other": ("scalar", x * 2),
        "mask": ("label", torch.ones(1, 9, 8, 5)),
    }
    return e | ({} if fid is None else {"file_id": fid})


def _owner(monkeypatch, t, e):
    def run(owner, owner_tio):
        with pytest.MonkeyPatch.context() as monkeypatch:
            drawn, randint = [], torch.randint
            monkeypatch.setattr(
                torch, "randint", lambda *a, **k: drawn.append(randint(*a, **k)) or drawn[-1]
            )
            out = t(build(owner_tio, e))
            monkeypatch.undo()
            return out, {"ResolutionDegradation": {"indices": [int(v) for v in drawn]}}

    return twin_run(run, owner, owner_tio)


def _tol(e, dtype, k=None):
    fft = 2e-6 if dtype in (torch.float32, torch.complex64) else 1e-12
    out = {}
    for n in ("input", "other"):
        m = float(e[n][1].abs().max())
        out[n] = fft * m + (0 if k is None else 2 * k * 2.0**-23 * m)
    return out


@pytest.mark.parametrize(
    "dtype, thick",
    [(d, ()) for d in (torch.float32, torch.float64, torch.complex64, torch.complex128)]
    + [(torch.float32, (3.0, 5.0)), (torch.float64, (3.0, 5.0))],
)
def test_the_lowpass_is_the_owners_given_its_draws(dtype, thick, monkeypatch):
    e = _entries(dtype)
    kw = {"fractions": (0.5, 0.7), "slice_thickness_mm_choices": thick, "keys": ("input", "other")}
    want, given = _owner(monkeypatch, owner.ResolutionDegradation(**kw), e)
    got = native.plane_stage_apply(_Resolution(**kw), build(T, e), None, given)
    assert_same(want, got, atol=_tol(e, dtype, 21 if thick else None), history=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int16])
def test_a_full_window_leaves_the_data_unchanged(dtype, monkeypatch):
    e = _entries(dtype)
    want, given = _owner(monkeypatch, owner.ResolutionDegradation((1.0,)), e)
    got = native.plane_stage_apply(_Resolution((1.0,)), build(T, e), None, given)
    assert_same(want, got, history=False)


def test_history_and_stamp_are_the_owners():
    kw = {"fractions": (0.33333,), "slice_thickness_mm_choices": (4.0,), "profile": "gauss"}
    want = owner.ResolutionDegradation(**kw)(build(owner_tio, _entries()))
    with T.draw_scope("s", pass_index=0, seed=0):
        got = _Resolution(**kw)(build(T, _entries()))
    assert want[owner.STAMP_KEY] == got[owner.STAMP_KEY]
    assert history(want) == history(got)


@pytest.mark.parametrize(
    "kw, fid",
    [({"fractions": (0.5,)}, None), ({"fractions": (0.5,), "keys": ("input", "zz")}, "f")],
)
def test_apply_time_errors_are_the_owners(kw, fid):
    raised = []
    for tio, mod in ((owner_tio, owner), (T, P)):
        with pytest.raises(Exception) as err, T.draw_scope("s", pass_index=0, seed=1):
            mod.ResolutionDegradation(**kw, run_seed=0)(build(tio, _entries(fid=fid)))
        raised.append((type(err.value), str(err.value)))
    assert raised[0] == raised[1]


@pytest.mark.parametrize(
    "kw",
    [{"fractions": ()}, {"fractions": (0.5, 1.5)}, {"fractions": (0,)},
     {"fractions": (0.5,), "slice_thickness_mm_choices": (0.0,)},
     {"fractions": (0.5,), "slice_thickness_mm_choices": (2.0,), "profile": "box"},
     {"fractions": (0.5,), "bogus": 1}],
)  # fmt: skip
def test_constructor_errors_are_the_owners(kw):
    raised = []
    for mod in (owner, P):
        with pytest.raises(Exception) as err:
            mod.ResolutionDegradation(**kw)
        raised.append((type(err.value), str(err.value)))
    assert raised[0] == raised[1]


def test_a_complex_image_with_a_thickness_is_refused_by_the_slice_profile():
    # The owner's slice profile drops the imaginary part; the plane's refuses complex by name.
    with (
        pytest.raises(TypeError, match="SliceProfileTransform on the plane"),
        T.draw_scope("s", pass_index=0, seed=1),
    ):
        _Resolution((0.5,), (3.0,))(build(T, _entries(torch.complex64)))


def test_the_profile_is_unread_without_a_thickness():
    # The owner builds a SliceProfileTransform only per thickness, so any profile passes here.
    for mod in (owner, P):
        mod.ResolutionDegradation((0.5,), profile="box")


def test_integer_and_half_images_are_refused_by_name():
    for dtype in (torch.int16, torch.float16):
        with (
            pytest.raises(TypeError, match="ResolutionDegradation on the plane"),
            T.draw_scope("s", pass_index=0, seed=1),
        ):
            _Resolution((0.5,))(build(T, _entries(dtype)))


def test_native_draws_cover_every_choice_evenly():
    counts = {}
    for k in range(300):
        with T.draw_scope(f"s{k}", pass_index=0, seed=3):
            s = _Resolution((0.4, 0.6, 0.8))(build(T, _entries(fid=f"scan_{k}")))
        stamp = s[owner.STAMP_KEY]
        counts[stamp] = counts.get(stamp, 0) + 1
    # 100 expected per choice; 4.9 standard deviations (sqrt(300 * 1/3 * 2/3) = 8.2) is 40.
    assert len(counts) == 3 and all(abs(c - 100) < 40 for c in counts.values()), counts


def test_a_misspelt_given_draw_raises():
    with pytest.raises(ValueError, match='has no option "index"'):
        native.plane_stage_apply(
            _Resolution((0.5,)), build(T, _entries()), {"index": (0, None)}
        )


def test_a_sample_draws_the_same_on_every_pass_and_run_seed_moves_it():
    # The owner's per_sample_generator keys on (run_seed, file_id, slice_index) only.
    def stamps(run_seed):
        out = []
        for p in range(3):
            with T.draw_scope("s", pass_index=p, seed=p + 1):
                t = _Resolution((0.2, 0.4, 0.6, 0.8), (2.6, 4.0), run_seed=run_seed)
                out.append(t(build(T, _entries()))[owner.STAMP_KEY])
        return out

    runs = [stamps(r) for r in range(6)]
    assert all(len(set(r)) == 1 for r in runs)
    assert len({r[0] for r in runs}) > 1
