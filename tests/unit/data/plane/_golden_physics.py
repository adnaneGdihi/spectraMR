"""``project+`` goldens of the physics simulation stages: ``NonCartesianSimulationTransform``,
``Sim2RankDegradationTransform`` (registry ops and the ``voxel_mm`` SENSE ops) and
``DigitalTwinDegradation``. Each random one is pinned under native draws and under given draws;
``test_golden_inputs_owner2.py`` runs the given-draw inputs through the owners."""

from __future__ import annotations

from functools import partial

import numpy as np
import torch

import spectramr.data.plane as T
import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._golden_common import apply, attempt, error, native_draws, subject

# --- NonCartesianSimulationTransform --------------------------------------------------------
NC_CASES = {
    f"{p}_{a:g}": {"pattern": p, "acceleration": a}
    for p in ("radial", "golden_angle", "spiral", "epi")
    for a in (2.0, 4.0)
}
NC_DTYPES = {"f64": torch.float64, "c64": torch.complex64, "i16": torch.int16}
NC_NOISE = {"pattern": "spiral", "enable_noise": True, "noise_level": 0.05}
NC_UNSERVED = ({"acceleration": 64.0}, {"acceleration": 0.0}, {"num_arms": 3})


def nc_entries(shape=(1, 32, 28, 2), dtype=torch.float32, fid: str = "f1") -> dict:
    g = torch.Generator().manual_seed(0)
    x = torch.rand(shape, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.rand(shape, generator=g, dtype=torch.float64))
    return {"input": ("scalar", x.to(dtype)), "file_id": fid, "slice_index": 2}


def nc_dtype_entries(name: str) -> dict:
    e = nc_entries((2, 17, 21, 1), torch.float64)
    e["input"] = ("scalar", (e["input"][1] * 100).to(NC_DTYPES[name]))
    return e


def nc_normals() -> tuple:
    """Two complex normals shaped as the samples: the owner's two ``randn_like`` calls."""
    clean = P.NonCartesianSimulationTransform(pattern="spiral")(subject(nc_entries()))
    shape = tuple(clean["measured_kspace"].shape)
    g = torch.Generator().manual_seed(21)
    return tuple(torch.randn(shape, generator=g, dtype=torch.complex64) for _ in range(2))


def nc_given() -> dict:
    r0, r1 = nc_normals()
    nl = NC_NOISE["noise_level"]
    noise = r0 * nl + 1j * r1 * nl
    given = {"noise": (noise.real.flatten().tolist(), noise.imag.flatten().tolist())}
    return {"NonCartesianSimulationTransform": given}


# --- Sim2RankDegradationTransform -----------------------------------------------------------
S2_THETA, S2_MASTER, COILS = 0.4, 12345, 4
S2_UNSERVED = (
    {"input_keys": {"qmaps": {"t1": "t1_map"}}},
)
VM_AFFINES = {"a": np.diag([1.0, 1.2, 2.0, 1.0]), "b": np.diag([0.9, 2.5, 3.0, 1.0])}
#: name -> (axis, axis_kwargs, affine, phase_encode_axis); square in-plane, so PE x RO is 16 x 16
VM_CASES = {
    f"{ax}_{a}_{pe}": (ax, kw, a, pe)
    for ax, kw in (("gfactor_noise", {"n_coils": COILS}), ("pi_residual_aliasing", {}))
    for a, pe in (("a", -1), ("b", -1), ("a", -2))
}


def s2_entries(dtype=torch.complex64, fid: str = "f0") -> dict:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 6, 5, 4, generator=g)
    if dtype == torch.complex64:
        x = (x + 1j * torch.randn(2, 6, 5, 4, generator=g)).to(dtype)
    else:
        x = x.abs().to(dtype)
    return {"input": ("scalar", x), "file_id": fid}


def s2_given(**extra) -> dict:
    return {"Sim2RankDegradationTransform": {"theta": S2_THETA, "master_seed": S2_MASTER, **extra}}


def vm_subject(affine, tio=T):
    g = torch.Generator().manual_seed(0)
    shape = (COILS, 16, 16, 2)
    x = torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))
    image = tio.ScalarImage(tensor=x.to(torch.complex64), affine=np.asarray(affine).copy())
    return tio.Subject({"input": image, "file_id": "f0"})


def vm_draws(axis: str) -> dict:
    """The SENSE kernel draws of ``S2_MASTER`` in the canonical (D, C, PE, RO) = (2, 4, 16, 16)."""
    from spectramr.infrastructure.physics.degradations._common import _generator, derive_axis_seed
    from spectramr.infrastructure.physics.per_sample_rng import (
        per_sample_normal_pair,
        per_sample_rand,
    )

    cpu, (b, c, h, w) = torch.device("cpu"), (2, COILS, 16, 16)
    seed = derive_axis_seed(S2_MASTER, axis)
    csm_gen = _generator(cpu, derive_axis_seed(seed, "csm"))
    csm = per_sample_rand(b, c, 8, generator=csm_gen, device=cpu)
    if axis == "gfactor_noise":
        gen = _generator(cpu, derive_axis_seed(seed, "noise"))
        re, im = per_sample_normal_pair(b, c, 1, h, w, generator=gen, device=cpu)
        return {"csm": csm.numpy(), "re": re.numpy(), "im": im.numpy()}
    eps = per_sample_rand(
        b * c, 4, 4, generator=_generator(cpu, derive_axis_seed(seed, "eps")), device=cpu
    )
    return {"csm": csm.numpy(), "eps": eps.numpy()}


def s2_stage(axis="gibbs", theta=S2_THETA, pe=-1, **kw):
    kw = {"run_seed": 0, **kw}
    return P.Sim2RankDegradationTransform(axis=axis, theta=theta, phase_encode_axis=pe, **kw)


# --- DigitalTwinDegradation -----------------------------------------------------------------
TW_MASTER, PE, RO, D, TW_COILS = 4321, 16, 12, 2, 2


def make_twin(size=(PE, RO), chain=("b0", "eddy_current", "chemical_shift")):
    from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
    flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain})
    return DigitalTwinSimulator(
        im_size=size, marker_type="none", mask_axis="phase", phase_encode_axis=-2, **flags
    )


def tw_provider(chain=("b0", "eddy_current", "chemical_shift")):
    from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider

    return TwinProvider(lambda size: make_twin(size, chain), size=(PE, RO))


def tw_entries(extent=None, fid: str = "f0") -> dict:
    """``extent``: the stamp's ``(offset, size)`` in TorchIO order, or ``None`` for no stamp."""
    from spectramr.core.acquired_extent import extent_stamp

    g = torch.Generator().manual_seed(0)
    e = {"kspace": ("scalar", torch.randn(2 * TW_COILS, PE, RO, D, generator=g)), "file_id": fid}
    if extent is not None:
        e["acquired_extent"] = extent_stamp(*extent)
    return e


TW_PADDED = ((2, 1, 0), (12, 10, D))
twin_stage = partial(P.DigitalTwinDegradation, run_seed=0)
TW_REPLAY = {"DigitalTwinDegradation": {"master_seed": TW_MASTER}}


# --- the digest cases -----------------------------------------------------------------------
def _non_cartesian() -> list:
    N = P.NonCartesianSimulationTransform
    outs = [apply(N(**kw), nc_entries()) for kw in NC_CASES.values()]
    outs += [apply(N(pattern="radial"), nc_dtype_entries(n)) for n in NC_DTYPES]
    target = {**nc_entries(), "target": ("scalar", torch.full((1, 32, 28, 2), 7.0))}
    outs += [
        apply(N(), target),
        apply(N(), {"other": ("scalar", torch.ones(1, 4, 4, 1)), "file_id": "f1"}),
    ]
    outs += [apply(N(**NC_NOISE), nc_entries(), given=nc_given())]
    noisy = {"pattern": "radial", "acceleration": 1.0, "enable_noise": True, "noise_level": 0.5}
    outs += native_draws(lambda: N(**noisy), lambda fid: nc_entries(fid=fid))
    outs += [apply(N(enable_noise=True, noise_level=0.1), nc_entries())]
    outs += [apply(N(im_size=(30, 28)), nc_entries()), error(lambda: N(pattern="rosette"))]
    outs += [
        attempt(lambda kw=kw: apply(N(pattern="radial", **kw), nc_entries())) for kw in NC_UNSERVED
    ]
    return outs


def _sim2rank() -> list:
    outs = [
        apply(s2_stage(pe=pe), s2_entries(d), given=s2_given())
        for pe in (-1, -2)
        for d in (torch.complex64, torch.float32)
    ]
    rician = s2_stage("rician", (0.2, 0.6), -2)
    drawn = subject(s2_entries(torch.float32))
    with T.draw_scope("f0", pass_index=0, seed=3):
        drawn = rician(drawn)
    args = next(a for n, a in drawn.applied_transforms if n == "Sim2RankDegradationTransform")
    replay = {
        "Sim2RankDegradationTransform": {
            "theta": args["theta_applied"],
            "master_seed": args["master_seed_applied"],
        }
    }
    outs += [apply(rician, s2_entries(torch.float32), given=replay), args]
    outs += native_draws(lambda: s2_stage(theta=(0.2, 0.6)), lambda fid: s2_entries(fid=fid))
    planned = [
        k.split("/", 1)[1]
        for k, r in native.plane_table()["degrade"].items()
        if k.startswith("physics_registry/") and r["status"] != "served"
    ]
    scope = ("s", 0, 1)
    outs.append(planned)
    outs += [
        attempt(lambda n=n: apply(s2_stage(n, 0.5), s2_entries(), scope=scope)) for n in planned
    ]
    outs += [
        attempt(lambda kw=kw: apply(s2_stage(theta=0.5, **kw), s2_entries(), scope=scope))
        for kw in S2_UNSERVED
    ]
    f64 = {**s2_entries(), "input": ("scalar", s2_entries()["input"][1].abs().double())}
    outs += [apply(s2_stage(theta=0.5), f64, scope=scope)]
    outs += [apply(s2_stage(theta=(0.2, 0.6)), s2_entries())]
    return outs


def _sim2rank_voxel_mm() -> list:
    outs = []
    for axis, kw, a, pe in VM_CASES.values():
        given = s2_given(draws=vm_draws(axis))
        outs += apply(
            s2_stage(axis, pe=pe, axis_kwargs=kw),
            {},
            given=given,
            build_with=lambda _, a=a: vm_subject(VM_AFFINES[a]),
        )
    outs += apply(
        s2_stage("gradient_delay"),
        {},
        given=s2_given(),
        build_with=lambda _: vm_subject(VM_AFFINES["a"]),
    )
    degenerate = np.diag([1.0, 0.0, 2.0, 1.0])
    for axis, kw in (("gfactor_noise", {"n_coils": COILS}), ("gibbs", {})):
        outs += apply(
            s2_stage(axis, axis_kwargs=kw),
            {},
            given=s2_given(),
            build_with=lambda _: vm_subject(degenerate),
        )
    return outs


def _digital_twin() -> list:
    stage = lambda: twin_stage(tw_provider(), pe_axis="W")  # noqa: E731
    outs = [
        apply(stage(), tw_entries(), given=TW_REPLAY),
        apply(stage(), tw_entries(TW_PADDED), given=TW_REPLAY),
    ]
    outs += native_draws(stage, lambda fid: tw_entries(fid=fid))
    outs += [apply(stage(), tw_entries())]
    outs += [
        error(lambda kw=kw: twin_stage(tw_provider(), pe_axis="W", **kw))
        for kw in ({"degradation_only": False},)
    ]
    outs += [apply(stage(), tw_entries(((-2, 0, 0), (PE, RO, D))), scope=("s", 0, 1))]
    under = twin_stage(tw_provider(("undersampling",)), pe_axis="W")
    outs += [apply(under, tw_entries(TW_PADDED), scope=("s", 0, 1))]
    e = tw_entries()
    del e["kspace"]
    e["input"] = ("scalar", torch.zeros(1, PE, RO, D))
    outs += [apply(stage(), e, scope=("s", 0, 1))]
    return outs


CASES = {
    "non_cartesian": _non_cartesian,
    "sim2rank_degradation": _sim2rank,
    "sim2rank_voxel_mm": _sim2rank_voxel_mm,
    "digital_twin_degradation": _digital_twin,
}
