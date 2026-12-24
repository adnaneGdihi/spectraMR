"""``SimulateULFFromQMaps`` against ``data/transforms/qmap_ulf_operator_transform.py`` with the
owner's thermal normals and tone uniforms injected: both renders within ``ULF_RTOL`` of their peak
(the FFT pair, libm against SLEEF ``exp``/``pow``/``sin``/``cos``, the tone ``einsum``'s order);
refusals and messages are the owner's; native draws are fixed per sample."""

from __future__ import annotations

from functools import partial

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T
from tests.utils.per_sample_seed import per_sample_generator

# run_seed=0 draws what an unseeded stage drew.
_QMaps = partial(P.SimulateULFFromQMaps, run_seed=0)

owner = twin(__name__, "spectramr.data.transforms.qmap_ulf_operator_transform")

#: Of each render's peak: the FFT pair's rounding (the ``FFT_RTOL`` precedent of rows 45 and 60)
#: on a signal whose stage-1 exponentials and tone phases differ by an ulp or two.
ULF_RTOL = 1e-6
J = 3  # the operator's EMI tones


def _entries(shape: tuple, dtype=torch.float32, fid: str = "f1") -> dict:
    g = torch.Generator().manual_seed(0)
    u = torch.rand(shape, generator=g, dtype=torch.float64)
    return {
        "pd": ("scalar", u.to(dtype)),
        "t1": (
            "scalar",
            (600.0 + 1400.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(dtype),
        ),
        "t2": (
            "scalar",
            (40.0 + 80.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(dtype),
        ),
        "file_id": fid,
        "slice_index": 3,
    }


def _owner_and_draws(kw: dict, entries: dict):
    """The owner's output and its draws, replayed from a generator seeded as the owner's."""
    def run(owner, owner_tio):
        t = owner.SimulateULFFromQMaps(**kw)
        subject = build(owner_tio, entries)
        gen = per_sample_generator(subject, "simulate_ulf_from_qmaps", run_seed=t.run_seed)
        c, x, y, z = entries[t.t1_map][1].shape
        draws = []
        for _ in range(1 + t.render_target):
            if not t.enable_noise:
                break
            re = torch.randn((z, c, x * y), generator=gen)
            im = torch.randn((z, c, x * y), generator=gen)
            u = per_sample_rand(z, x * J + c * J, generator=gen) if t.enable_emi else torch.zeros(0)
            draws.append((re.flatten().tolist(), im.flatten().tolist(), u.flatten().tolist()))
        return t(subject), {"SimulateULFFromQMaps": {"draws": draws}}

    return twin_run(run, owner, owner_tio)


def _tols(want, keys) -> dict:
    return {k: ULF_RTOL * float(want[k].data.abs().max()) for k in keys}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(1, 8, 6, 2), (2, 7, 9, 3), (1, 16, 16, 1)])
def test_render_is_the_owners_given_its_draws(shape, dtype) -> None:
    kw = {"b0_source": 3.0, "run_seed": 11}
    e = _entries(shape, dtype)
    want, given = _owner_and_draws(kw, e)
    got = native.plane_stage_apply(_QMaps(**kw), build(T, e), None, given)
    assert_same(want, got, atol=_tols(want, ("input", "target")), history=False)


@pytest.mark.parametrize(
    "kw",
    [
        {"render_target": False},
        {"enable_emi": False},
        {"enable_noise": False},
        {"enable_maxwell": True, "enable_gnl": True},
        {"b0_target": 0.3, "beta": 0.3, "gamma_t2": 0.1, "tr": 30.0, "te": 5.0},
        {"output_image": "ulf", "target_image": "t1", "t1_map": "t1", "rho_map": "pd"},
    ],
    ids=["no_target", "no_emi", "no_noise", "maxwell_gnl", "options", "keys"],
)
def test_options_are_the_owners_given_its_draws(kw: dict) -> None:
    kw = {"b0_source": 1.5, "run_seed": 2, **kw}
    e = _entries((1, 9, 5, 2))
    want, given = _owner_and_draws(kw, e)
    got = native.plane_stage_apply(_QMaps(**kw), build(T, e), None, given)
    keys = [kw.get("output_image", "input")] + [kw.get("target_image", "target")] * (
        kw.get("render_target", True)
    )
    assert_same(want, got, atol=_tols(want, keys), history=False)


@pytest.mark.parametrize(
    ("b0_source", "b0_target"), [(3.0, 0.064), (1.5, 0.3), (7.0, 0.064), (0.3, 0.3)]
)
def test_b0_source_is_the_owners_given_its_draws(b0_source: float, b0_target: float) -> None:
    kw = {
        "b0_source": b0_source,
        "b0_target": b0_target,
        "render_target": True,
        "enable_gnl": False,
        "enable_maxwell": False,
        "run_seed": 5,
    }
    e = _entries((1, 9, 5, 2))
    want, given = _owner_and_draws(kw, e)
    got = native.plane_stage_apply(_QMaps(**kw), build(T, e), None, given)
    assert_same(want, got, atol=_tols(want, ("input", "target")), history=False)


def test_history_is_the_owners() -> None:
    e = _entries((1, 5, 6, 1))
    want = owner.SimulateULFFromQMaps(b0_source=3.0)(build(owner_tio, e))
    with T.draw_scope("f1", pass_index=0, seed=1):
        got = _QMaps(b0_source=3.0)(build(T, e))
    assert history(got) == history(want)


def test_native_draws_are_fixed_per_sample_and_differ_between_samples() -> None:
    outs = []
    for fid, p in (("a", 0), ("a", 1), ("b", 0)):
        with T.draw_scope("s", pass_index=p, seed=1):
            out = _QMaps(b0_source=3.0, run_seed=2)(
                build(T, _entries((1, 9, 7, 1), fid=fid))
            )
        outs.append(out["input"].data)
    assert torch.equal(outs[0], outs[1]) and not torch.equal(outs[0], outs[2])


def test_a_draw_outside_a_draw_scope_raises() -> None:
    with pytest.raises(RuntimeError, match="draw_scope"):
        _QMaps(b0_source=3.0)(build(T, _entries((1, 4, 4, 1))))


def test_without_noise_nothing_is_drawn() -> None:
    e = _entries((1, 4, 6, 1))
    want = owner.SimulateULFFromQMaps(b0_source=3.0, enable_noise=False)(build(owner_tio, e))
    got = _QMaps(b0_source=3.0, enable_noise=False)(build(T, e))
    assert_same(want, got, atol=_tols(want, ("input", "target")))


@pytest.mark.parametrize("kw", [{"b0_source": 0.0}, {"b0_source": 3.0, "b0_target": -1.0}])
def test_bad_options_raise_the_owners_error(kw: dict) -> None:
    with pytest.raises(ValueError) as want:
        owner.SimulateULFFromQMaps(**kw)
    with pytest.raises(ValueError) as got:
        _QMaps(**kw)
    assert str(got.value) == str(want.value)


def test_a_nonzero_maxwell_phase_is_refused_by_name() -> None:
    t = _QMaps(b0_source=3.0, enable_maxwell=True)
    t._maxwell_is_zero = False
    with T.draw_scope("f1", seed=1), pytest.raises(ValueError, match="enable_maxwell"):
        t(build(T, _entries((1, 4, 4, 1))))


def _bad(case: str) -> dict:
    e = _entries((1, 4, 6, 2))
    if case == "missing":
        del e["t2"]
    elif case == "seconds":
        e["t1"] = ("scalar", torch.full((1, 4, 6, 2), 1.2))
    elif case == "no_file_id":
        del e["file_id"]
    elif case == "complex":
        e["pd"] = ("scalar", e["pd"][1].to(torch.complex64))
    elif case == "half":
        e["t2"] = ("scalar", e["t2"][1].half())
    return e


@pytest.mark.parametrize("case", ["missing", "seconds", "no_file_id", "complex", "half"])
def test_apply_errors_are_the_owners(case: str) -> None:
    e = _bad(case)
    with pytest.raises((ValueError, TypeError)) as want:
        owner.SimulateULFFromQMaps(b0_source=3.0)(build(owner_tio, e))
    with T.draw_scope("f1", seed=1), pytest.raises(type(want.value)) as got:
        _QMaps(b0_source=3.0)(build(T, e))
    assert str(got.value) == str(want.value)
