"""``Sim2RankDegradationTransform`` (the stage over ``degrade/``) against
``data/transforms/sim2rank_degradation.py`` with the owner's ``(theta, master)`` injected: bitwise
for the registry op ``gibbs`` (no draws; FFT, so ``FFT_RTOL`` of the image's peak, 1e-6 for
complex64 and float32). Refusals are by name;
native draws are fixed per sample and differ across samples, and a draw outside a scope raises."""

from __future__ import annotations

import pickle
import re
from functools import partial
from typing import TypedDict, Unpack

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

# run_seed=0 draws what an unseeded stage drew.
_Sim2Rank = partial(P.Sim2RankDegradationTransform, run_seed=0)

owner = twin(__name__, "spectramr.data.transforms.sim2rank_degradation")

THETA, MASTER = 0.4, 12345
FFT_RTOL = 1e-6


def _entries(dtype=torch.complex64, file_id="f0"):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 6, 5, 4, generator=g)
    if dtype == torch.complex64:
        x = (x + 1j * torch.randn(2, 6, 5, 4, generator=g)).to(dtype)
    else:
        x = x.abs().to(dtype)
    return {"input": ("scalar", x), "file_id": file_id}


def _planned_registry_ops():
    rows = native.plane_table()["degrade"]
    return [
        k.split("/", 1)[1]
        for k, r in rows.items()
        if k.startswith("physics_registry/") and r["status"] != "served"
    ]


@pytest.mark.parametrize("pe", [-1, -2])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32])
def test_gibbs_is_the_owners_given_its_draws(pe, dtype, monkeypatch):
    e = _entries(dtype)
    monkeypatch.setattr(
        owner.Sim2RankDegradationTransform, "_draw", lambda self, subject: (THETA, MASTER)
    )
    want = owner.Sim2RankDegradationTransform(axis="gibbs", theta=THETA, phase_encode_axis=pe)(
        build(owner_tio, e)
    )
    stage = _Sim2Rank(axis="gibbs", theta=THETA, phase_encode_axis=pe)
    got = native.plane_stage_apply(
        stage,
        build(T, e),
        None,
        {"Sim2RankDegradationTransform": {"theta": THETA, "master_seed": MASTER}},
    )
    peak = float(want["input"].data.abs().max())
    assert_same(want, got, atol={"input": FFT_RTOL * peak}, history=False)


def test_a_planned_registry_op_raises_by_name():
    names = _planned_registry_ops()
    assert names, "the degradation table lists no planned registry op to refuse"
    for name in names:
        with (
            pytest.raises(Exception, match=re.escape(name)),
            T.draw_scope("s", pass_index=0, seed=1),
        ):
            native.plane_stage_apply(
                _Sim2Rank(axis=name, theta=0.5, phase_encode_axis=-1),
                build(T, _entries()),
            )


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"input_keys": {"qmaps": {"t1": "t1_map"}}}, "input_keys"),
    ],
)
def test_unserved_options_raise_by_name(kw, match):
    with pytest.raises(ValueError, match=match), T.draw_scope("s", pass_index=0, seed=1):
        native.plane_stage_apply(
            _Sim2Rank(axis="gibbs", theta=0.5, phase_encode_axis=-1, **kw),
            build(T, _entries()),
        )


def test_a_float64_image_raises_by_name():
    e = _entries()
    e["input"] = ("scalar", e["input"][1].abs().double())
    with (
        pytest.raises(TypeError, match="complex64 or float32"),
        T.draw_scope("s", pass_index=0, seed=1),
    ):
        native.plane_stage_apply(
            _Sim2Rank(axis="gibbs", theta=0.5, phase_encode_axis=-1),
            build(T, e),
        )


def test_a_native_draw_outside_a_scope_raises():
    with pytest.raises(RuntimeError, match="draw_scope"):
        _Sim2Rank(axis="gibbs", theta=(0.2, 0.6), phase_encode_axis=-1)(
            build(T, _entries())
        )


def test_native_draws_are_fixed_per_sample_and_differ_across_samples():
    stage = _Sim2Rank(axis="gibbs", theta=(0.2, 0.6), phase_encode_axis=-1)
    outs = []
    for sample, pass_index, seed in (("a", 0, 1), ("b", 1, 1), ("a", 0, 1)):
        e = _entries(file_id=sample)
        with T.draw_scope(sample, pass_index=pass_index, seed=seed):
            outs.append(stage(build(T, e))["input"].data)
    assert torch.equal(outs[0], outs[2])
    assert not torch.equal(outs[0], outs[1])


class _Options(TypedDict, total=False):
    axis: str
    theta: float | list[float] | tuple[float, float]
    phase_encode_axis: int
    input_domain: str
    source: str
    run_seed: int


DRAWN = ("theta_applied", "master_seed_applied")


def _entry(subject):
    """The one history entry of the stage."""
    entries = [a for n, a in subject.applied_transforms if n == "Sim2RankDegradationTransform"]
    assert len(subject.applied_transforms) == len(entries) == 1, subject.applied_transforms
    return entries[0]


def test_the_history_records_the_owners_drawn_keys_and_types():
    kw: _Options = {"axis": "rician", "theta": (0.2, 0.6), "phase_encode_axis": -1, "run_seed": 3}
    e = _entries(torch.float32)
    mine = owner.Sim2RankDegradationTransform(**kw)
    mine(build(owner_tio, e))
    want = {k: mine.applied_record()[k] for k in DRAWN}
    stage = _Sim2Rank(**kw)
    with T.draw_scope("f0", pass_index=0, seed=3):
        args = _entry(stage(build(T, e)))
    got = {k: args[k] for k in DRAWN}
    assert {k: type(v) for k, v in got.items()} == {k: type(v) for k, v in want.items()}
    assert {k: torch.as_tensor(v).shape for k, v in got.items()} == {
        k: torch.as_tensor(v).shape for k, v in want.items()
    }
    assert 0.2 <= got["theta_applied"] <= 0.6
    # The frozen owner still names its one seeding.
    assert stage.applied_record().keys() == mine.applied_record().keys() - {"seeding"}


def test_replaying_the_recorded_draws_gives_the_same_bytes():
    stage = _Sim2Rank(axis="rician", theta=(0.2, 0.6), phase_encode_axis=-2)
    e = _entries(torch.float32)
    with T.draw_scope("f0", pass_index=0, seed=3):
        drawn = stage(build(T, e))
    args = _entry(drawn)
    given = {"theta": args["theta_applied"], "master_seed": args["master_seed_applied"]}
    replay = native.plane_stage_apply(
        stage, build(T, e), None, {"Sim2RankDegradationTransform": given}
    )
    assert torch.equal(replay["input"].data, drawn["input"].data)
    assert _entry(replay) == args


def test_one_history_entry_through_a_compose():
    stage = _Sim2Rank(axis="gibbs", theta=THETA, phase_encode_axis=-1)
    with T.draw_scope("f0", pass_index=0, seed=3):
        args = _entry(T.Compose([stage])(build(T, _entries())))
    assert args["theta_applied"] == THETA


def _phantom(dtype=torch.float32):
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    disc = (((yy - 32) ** 2 + (xx - 32) ** 2) < 400).double()
    img = 0.2 + disc + 0.1 * torch.sin(xx / 3.0) * disc
    return img[None, :, :, None].to(dtype)


def _apply(x=None, file_id="f0", **kw: Unpack[_Options]):
    kw = {"axis": "complex_gaussian", "theta": 0.5, "phase_encode_axis": -2, **kw}
    entries = {"input": ("scalar", _phantom() if x is None else x)}
    if file_id:
        entries["file_id"] = file_id
    with T.draw_scope("s", pass_index=0, seed=1):
        return _Sim2Rank(**kw)(build(T, entries))


@pytest.mark.parametrize("theta", [1.5, [0.6, 0.2]])
def test_a_theta_outside_the_unit_range_or_reversed_is_refused(theta):
    with pytest.raises(ValueError, match=r"theta must be a value or a \(lo, hi\) range in \[0, 1\]"):
        _apply(theta=theta)


@pytest.mark.parametrize("theta", [[0.5], [0.1, 0.2, 0.3], []])
def test_a_theta_sequence_not_of_length_two_is_refused_at_construction(theta):
    with pytest.raises(ValueError, match="theta must be"):
        _Sim2Rank(axis="gibbs", theta=theta, phase_encode_axis=-1)


def test_a_scalar_theta_is_the_degenerate_range():
    stage = _Sim2Rank(axis="gibbs", theta=0.5, phase_encode_axis=-1)
    assert stage.theta == (0.5, 0.5)


def test_an_unknown_axis_is_refused_naming_it_and_the_valid_set():
    with pytest.raises(Exception, match="rigid_motoin") as err:
        _apply(axis="rigid_motoin")
    assert "Valid:" in str(err.value) and "adc_clipping" in str(err.value)


def test_an_unknown_axis_kwarg_is_refused():
    with pytest.raises(TypeError, match="snr_minimum_db"):
        _apply(axis_kwargs={"snr_minimum_db": 3})


def test_signed_held_half_and_unkeyed_inputs_are_refused():
    with pytest.raises(ValueError, match="negative values"):
        _apply(_phantom() - 1.0, axis="rician")
    with pytest.raises(TypeError, match="float16"):
        _apply(_phantom(torch.float16), axis="rician")
    with pytest.raises(ValueError, match="file_id"):
        _apply(file_id=None, axis="rician")


def test_a_pickled_stage_degrades_as_the_original():
    t = _Sim2Rank(axis="rician", theta=0.5, phase_encode_axis=-1)
    clone = pickle.loads(pickle.dumps(t))
    outs = []
    for stage in (t, clone):
        with T.draw_scope("s", pass_index=0, seed=1):
            outs.append(stage(build(T, {"input": ("scalar", _phantom()), "file_id": "f0"}))["input"].data)
    assert torch.equal(outs[0], outs[1])


def _upstream():
    from spectramr.config.schemas import severity_axes
    from spectramr.core.metrics.meta_evaluation.simulator import DEGRADATION_LIBRARY
    from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY

    return {
        "physics_registry": set(DEGRADATION_REGISTRY),
        "twin_native": set(severity_axes.NATIVE_DEGRADATION_AXES),
        "core_library": set(DEGRADATION_LIBRARY),
    }


def test_the_table_lists_every_upstream_operation_served_or_refused_with_a_reason():
    table = native.plane_table()["degrade"]
    listed = {tuple(k.split("/", 1)) for k in table}
    assert listed == {(s, a) for s, axes in _upstream().items() for a in axes}
    for key, row in table.items():
        assert row["status"] in ("served", "refused"), key
        assert row["status"] == "served" or row["reason"], key


_PLAIN = [(s, a) for s in ("twin_native", "core_library") for a in sorted(_upstream()[s])]


@pytest.mark.parametrize("source, axis", _PLAIN)
def test_every_twin_and_core_operation_degrades_a_magnitude_slice(source, axis):
    x = _phantom()
    stage = _Sim2Rank(
        source=source, axis=axis, theta=0.6, phase_encode_axis=-2, run_seed=4
    )
    with T.draw_scope("s", pass_index=0, seed=1):
        out = stage(build(T, {"input": ("scalar", x), "file_id": "f0"}))["input"].data
    assert out.dtype == x.dtype and out.shape == x.shape and torch.isfinite(out).all()
    assert not torch.equal(out, x)


def test_a_kspace_output_domain_is_refused_at_construction():
    with pytest.raises(ValueError, match="the operations act on image slices"):
        _Sim2Rank(
            axis="complex_gaussian", theta=0.5, phase_encode_axis=-2, input_domain="kspace"
        )


def _multicoil_axes():
    from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
    from spectramr.infrastructure.physics.degradations.spec import Requirement

    return sorted(a for a, sp in DEGRADATION_REGISTRY.items() if Requirement.MULTICOIL in sp.requires)


@pytest.mark.parametrize("axis", _multicoil_axes())
def test_a_multicoil_axis_degrades_complex_coils(axis):
    coils = torch.polar(_phantom().expand(4, -1, -1, -1).contiguous(), torch.full((4, 64, 64, 1), 0.2))
    out = _apply(coils, axis=axis)["input"].data
    assert out.dtype == coils.dtype and out.shape == coils.shape and not torch.equal(out, coils)


_COMPLEX_ONLY = {
    "concomitant_phase": "moves only phase",
    "correlated_coil_noise": "coil-resolved complex",
    "coil_dropout": "coil-resolved complex",
    "pi_residual_aliasing": "coil-resolved complex",
}


@pytest.mark.parametrize("composed", [False, True])
@pytest.mark.parametrize("axis, match", _COMPLEX_ONLY.items())
def test_a_real_input_is_refused_for_a_phase_or_coil_axis(axis, match, composed):
    stage = _Sim2Rank(axis=axis, theta=0.6, phase_encode_axis=-1)
    call = T.Compose([stage]) if composed else stage
    with pytest.raises(ValueError, match=match), T.draw_scope("s", pass_index=0, seed=1):
        call(build(T, _entries(torch.float32)))
