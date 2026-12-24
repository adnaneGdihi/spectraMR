"""The ``project+`` golden inputs of the draw-heavy and physics stages give the Python owner's
result on the plane, at the parity files' tolerances. Given draws are either re-derived from the
owner and checked equal to the recorded literals, or injected into it. Bucket C."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
import tests.unit.data.plane._golden_draws2 as R
import tests.unit.data.plane._golden_physics as Y
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T
from tests.utils.tkbn_oracle import needs_tkbn

FFT_RTOL, ULF_RTOL, G_RTOL, PI_RTOL = 1e-6, 1e-6, 1e-5, 5e-4
KSPACE_RTOL, IMAGE_RTOL, TRAJ_RTOL = 5e-3, 2e-3, 2e-6


def _same_error(owner_fn, plane_fn):
    with pytest.raises(Exception) as want:
        owner_fn()
    with pytest.raises(type(want.value)) as got:
        plane_fn()
    assert str(got.value) == str(want.value)


def _owner_draws(owner, tio, kw):
    from tests.utils.per_sample_seed import per_sample_generator

    t = owner.OperatorConsistentAugmentation(**kw)
    s = build(tio, R.oca_entries())
    el = t.draw_element(s, 0)
    gen = per_sample_generator(
        s, owner.AUGMENTATION_NAME, run_seed=t.run_seed, salt=("noise", "kspace", 0)
    )
    c, w, h, d = R.OCA_SHAPE
    size = (d, w, h, c) if t.pe_axis == "W" else (d, h, w, c)
    re = torch.randn(size, generator=gen, dtype=torch.float64)
    im = torch.randn(size, generator=gen, dtype=torch.float64)
    noise = torch.view_as_real(torch.complex(re, im) / (2.0**0.5)).numpy()
    return (el.group.value, el.shift), noise, t(s)


@pytest.mark.parametrize("name", sorted(R.OCA_CASES))
def test_operator_consistent_given_the_owners_draws(name):
    owner = twin(__name__, "spectramr.data.transforms.operator_consistent_augmentation")

    kw, element, flat = R.OCA_CASES[name]
    drawn, noise, want = twin_run(_owner_draws, owner, owner_tio, kw)
    assert drawn == element
    assert np.array_equal(noise.reshape(-1), np.asarray(flat))
    stage = P.OperatorConsistentAugmentation(**kw)
    got = native.plane_stage_apply(
        stage, build(T, R.oca_entries()), None, R.oca_given(element, flat)
    )
    assert_same(
        want, got, atol={"kspace": FFT_RTOL * float(want["kspace"].data.abs().max())}, history=False
    )


def test_operator_consistent_option_errors():
    owner = twin(__name__, "spectramr.data.transforms.operator_consistent_augmentation")

    for b in R.OCA_BAD:
        kw = {**R.OCA_BAD_BASE, **b}
        _same_error(
            lambda kw=kw: owner.OperatorConsistentAugmentation(**kw),
            lambda kw=kw: P.OperatorConsistentAugmentation(**kw),
        )


@pytest.mark.parametrize("name", sorted(R.Q_CASES))
def test_qmap_ulf_given_the_owners_draws(name):
    from tests.utils.per_sample_seed import per_sample_generator

    owner = twin(__name__, "spectramr.data.transforms.qmap_ulf_operator_transform")
    from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand

    kw, draws = R.Q_CASES[name]
    t = owner.SimulateULFFromQMaps(**kw)
    s = build(owner_tio, R.q_entries())
    gen = per_sample_generator(s, "simulate_ulf_from_qmaps", run_seed=t.run_seed)
    c, x, y, z = R.Q_SHAPE
    derived = []
    for _ in range(1 + t.render_target):
        re = torch.randn((z, c, x * y), generator=gen)
        im = torch.randn((z, c, x * y), generator=gen)
        u = per_sample_rand(z, x * 3 + c * 3, generator=gen) if t.enable_emi else torch.zeros(0)
        derived.append((re.flatten().tolist(), im.flatten().tolist(), u.flatten().tolist()))
    assert derived == draws
    want = t(s)
    got = native.plane_stage_apply(
        P.SimulateULFFromQMaps(**kw), build(T, R.q_entries()), None, R.q_given(draws)
    )
    keys = ["input"] + ["target"] * kw.get("render_target", True)
    atol = {k: ULF_RTOL * float(want[k].data.abs().max()) for k in keys}
    assert_same(want, got, atol=atol, history=False)


def test_qmap_ulf_errors():
    owner = twin(__name__, "spectramr.data.transforms.qmap_ulf_operator_transform")

    for kw in R.Q_BAD:
        _same_error(
            lambda kw=kw: owner.SimulateULFFromQMaps(**kw),
            lambda kw=kw: P.SimulateULFFromQMaps(**kw),
        )
    for case in R.Q_APPLY_ERRORS:
        e = R.q_bad(case)

        def plane(e=e):
            with T.draw_scope("f1", seed=1):
                P.SimulateULFFromQMaps(b0_source=3.0)(build(T, e))

        _same_error(
            lambda e=e: owner.SimulateULFFromQMaps(b0_source=3.0)(build(owner_tio, e)), plane
        )


def _nc_tols(want) -> dict:
    def peak(k):
        return float(want[k].data.abs().max() if k == "input" else want[k].abs().max())

    return {
        "input": IMAGE_RTOL * peak("input"),
        "measured_kspace": KSPACE_RTOL * peak("measured_kspace"),
        "trajectory": TRAJ_RTOL * peak("trajectory"),
        "dcf": TRAJ_RTOL * peak("dcf"),
    }


@needs_tkbn
@pytest.mark.parametrize("name", [*Y.NC_CASES, *Y.NC_DTYPES, "noise"])
def test_non_cartesian(name, monkeypatch):
    owner = twin(__name__, "spectramr.data.transforms.non_cartesian")

    if name in Y.NC_CASES:
        kw, e, given = Y.NC_CASES[name], Y.nc_entries(), None
    elif name in Y.NC_DTYPES:
        kw, e, given = {"pattern": "radial"}, Y.nc_dtype_entries(name), None
    else:
        kw, e, given = Y.NC_NOISE, Y.nc_entries(), Y.nc_given()
        normals = list(Y.nc_normals())
        monkeypatch.setattr(
            owner.torch,
            "randn_like",
            lambda t, *a, **k: normals.pop(0).reshape(t.shape).to(t.dtype),
        )
    want = owner.NonCartesianSimulationTransform(**kw)(build(owner_tio, e))
    stage = P.NonCartesianSimulationTransform(**kw)
    got = native.plane_stage_apply(stage, build(T, e), None, given) if given else stage(build(T, e))
    assert_same(want, got, atol=_nc_tols(want), history=given is None)


@pytest.mark.parametrize("pe", [-1, -2])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32])
def test_sim2rank_gibbs_given_its_draws(pe, dtype, monkeypatch):
    owner = twin(__name__, "spectramr.data.transforms.sim2rank_degradation")

    monkeypatch.setattr(
        owner.Sim2RankDegradationTransform, "_draw", lambda self, subject: (Y.S2_THETA, Y.S2_MASTER)
    )
    kw = {"axis": "gibbs", "theta": Y.S2_THETA, "phase_encode_axis": pe}
    want = owner.Sim2RankDegradationTransform(**kw)(build(owner_tio, Y.s2_entries(dtype)))
    got = native.plane_stage_apply(
        Y.s2_stage(pe=pe), build(T, Y.s2_entries(dtype)), None, Y.s2_given()
    )
    assert_same(
        want, got, atol={"input": FFT_RTOL * float(want["input"].data.abs().max())}, history=False
    )


@pytest.mark.parametrize("name", [*Y.VM_CASES, "gradient_delay"])
def test_sim2rank_voxel_mm_given_its_draws(name, monkeypatch):
    owner = twin(__name__, "spectramr.data.transforms.sim2rank_degradation")

    monkeypatch.setattr(
        owner.Sim2RankDegradationTransform, "_draw", lambda self, subject: (Y.S2_THETA, Y.S2_MASTER)
    )
    axis, kw, a, pe = Y.VM_CASES.get(name, ("gradient_delay", {}, "a", -1))
    affine = Y.VM_AFFINES[a]
    want = owner.Sim2RankDegradationTransform(
        axis=axis, theta=Y.S2_THETA, phase_encode_axis=pe, axis_kwargs=kw
    )(Y.vm_subject(affine, owner_tio))
    extra = {} if axis == "gradient_delay" else {"draws": Y.vm_draws(axis)}
    s = Y.vm_subject(affine)
    x = s["input"].data.clone()
    got = native.plane_stage_apply(
        Y.s2_stage(axis, pe=pe, axis_kwargs=kw), s, None, Y.s2_given(**extra)
    )["input"].data
    want = want["input"].data
    if axis == "gradient_delay":
        assert (got - want).abs().max() <= FFT_RTOL * want.abs().max()
        return
    term = (want - x).abs().max()
    assert term > 0
    assert (got - want).abs().max() / term <= (G_RTOL if axis == "gfactor_noise" else PI_RTOL)


class _NativeTwin:
    """The owner's twin call with the plan the plane runs, unpadded and padded as the provider does."""

    acquisition_geometry = None

    def __init__(self, twin):
        from spectramr.data.plane.project.digital_twin_plan import twin_plan

        self.plan = twin_plan(twin)

    def __call__(self, x, *, degradation_only, coil_sensitivities, seed, acquired=None):
        from spectramr.infrastructure.physics.digital_twin.provider import in_plane_size
        from spectramr.infrastructure.physics.digital_twin.regions import (
            checked_region,
            pad_to,
            unpad,
        )

        region = checked_region(acquired, in_plane_size(x))
        padded = region is not None and not region.is_whole_input
        xin = (unpad(x, region) if padded else x).contiguous()
        out = np.empty_like(xin.numpy())
        native.degrade_twin_into(xin.numpy(), out, *self.plan, Y.TW_MASTER)
        y = torch.from_numpy(out)
        return (pad_to(y, region) if padded else y,)


@pytest.mark.parametrize("extent", [None, Y.TW_PADDED], ids=["whole", "padded"])
def test_digital_twin_round_trip(extent):
    owner = twin(__name__, "spectramr.data.transforms.tio_physics")

    e = Y.tw_entries(extent)
    want = owner.DigitalTwinDegradation(_NativeTwin(Y.make_twin()), pe_axis="W")(
        build(owner_tio, e)
    )
    stage = P.DigitalTwinDegradation(Y.tw_provider(), pe_axis="W")
    got = native.plane_stage_apply(stage, build(T, e), None, Y.TW_REPLAY)
    peak = float(want["input"].data.abs().max())
    assert_same(want, got, atol={"input": FFT_RTOL * peak}, history=False)
