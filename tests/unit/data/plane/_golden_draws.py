"""``project+`` goldens of the random stages whose draws are small enough to write out:
``JointKSpaceImageRotation`` and ``SyntheticLesionTransform``. Each is pinned twice: its native
draws (three samples, two passes) and its output under the given draws below, which
``test_golden_inputs_owner.py`` injects into the Python owner."""

from __future__ import annotations

from functools import partial

import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._golden_common import apply, error, native_draws

# --- JointKSpaceImageRotation ---------------------------------------------------------------
JR_KW = {"max_shift_px": 3, "seed": 5, "run_seed": 11}
#: name -> (group, dtype, shape, (angle, shift)): the element is given, not drawn
JR_CASES = {
    "so2_f32": ("SO2", torch.float32, (1, 7, 5, 2), (1.2345, (0, 0))),
    "se2_c64": ("SE2", torch.complex64, (2, 6, 9, 3), (4.0, (2, -1))),
    "se2_f64": ("SE2", torch.float64, (1, 8, 8, 1), (0.5, (-3, 1))),
    "se2_c128": ("SE2", torch.complex128, (1, 7, 5, 2), (2.75, (1, 3))),
}
JR_BAD = ({"group": "SE3"}, {"angle_distribution": "normal"})
JR_APPLY_ERRORS = {
    "int64": ({}, lambda: torch.ones(1, 4, 4, 1, dtype=torch.int64)),
    "negative_shift": ({"group": "SE2", "max_shift_px": -2}, lambda: torch.ones(1, 4, 4, 1)),
    "float16": ({}, lambda: torch.ones(1, 4, 4, 1, dtype=torch.float16)),
}


def jr_entries(dtype=torch.float32, shape=(1, 9, 7, 1), fid: str = "f1") -> dict:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.randn(shape, generator=g, dtype=torch.float64))
    label = (torch.arange(x.numel()).reshape(shape) % 3).float()
    return {
        "input": ("scalar", x.to(dtype)),
        "mri": ("label", label),
        "other": ("scalar", x.real.float()),
        "file_id": fid,
        "slice_index": 2,
    }


def jr_kw(group: str) -> dict:
    return {**JR_KW, "group": group}


def jr_given(angle: float, shift: tuple) -> dict:
    return {"JointKSpaceImageRotation": {"angle": angle, "shift": shift}}


# --- SyntheticLesionTransform ---------------------------------------------------------------
LESION_SHAPE = (1, 8, 8, 4)
#: name -> (kw, centres (voxels), radius uniforms, amplitude normals); radii in [3, 8]
LESION_CASES = {
    "wmh_2": (
        {"lesion_type": "wmh", "n_lesions": 2, "intensity_jitter": 0.1},
        [(2, 5, 1), (6, 1, 3)],
        [0.3, 0.8],
        [0.5, -0.2],
    ),
    "tumour_1": (
        {"lesion_type": "tumour_core", "n_lesions": 1, "intensity_jitter": 0.1},
        [(4, 3, 2)],
        [0.55],
        [1.1],
    ),
    "edema_flat": (
        {"lesion_type": "edema", "n_lesions": 2, "intensity_jitter": 0.0},
        [(0, 7, 0), (7, 0, 3)],
        [0.0, 1.0],
        [0.9, 0.4],
    ),
    "keys_jitter": (
        {
            "n_lesions": 2,
            "radius_voxels": [3.0, 8.0],
            "intensity_jitter": 0.5,
            "keys": ["input", "target"],
        },
        [(2, 5, 1), (6, 1, 3)],
        [0.3, 0.8],
        [0.5, -1.3],
    ),
}
LESION_BAD = ({"lesion_type": "nope"}, {"n_lesions": 0}, {"intensity_jitter": -1.0})


def lesion_entries(fid: str = "f1", target: bool = False) -> dict:
    n = LESION_SHAPE[1] * LESION_SHAPE[2] * LESION_SHAPE[3]
    x = ((torch.arange(n) % 7).float() / 7.0 + 0.1).reshape(LESION_SHAPE)
    e = {"input": ("scalar", x), "file_id": fid}
    if target:
        e["target"] = ("scalar", x * 0.5 + 0.05)
    return e


def lesion_given(kw: dict, centres, radii_u, zs) -> dict:
    """The lesions the owner builds from these draws: centre fractions, radius, amplitude."""
    jitter = kw["intensity_jitter"]
    rows = []
    for c, u, z in zip(centres, radii_u, zs, strict=True):
        frac = [c[d] / max(LESION_SHAPE[d + 1] - 1, 1) for d in range(3)]
        rows.append([*frac, 3.0 + 5.0 * u, 1.0 + jitter * z if jitter > 0 else 1.0])
    return {"SyntheticLesionTransform": {"lesions": torch.tensor(rows, dtype=torch.float64)}}


# --- the digest cases -----------------------------------------------------------------------
def _joint_rotation() -> list:
    J = partial(P.JointKSpaceImageRotation, run_seed=0)
    outs = [
        apply(J(**jr_kw(g)), jr_entries(d, s), given=jr_given(*el))
        for g, d, s, el in JR_CASES.values()
    ]
    outs += native_draws(lambda: J(**jr_kw("SE2")), lambda fid: jr_entries(fid=fid))
    outs += [apply(J(), jr_entries())]
    outs += [error(lambda kw=kw: J(**kw)) for kw in JR_BAD]
    return outs + [
        apply(J(**kw), {"input": ("scalar", m()), "file_id": "f1"}, scope=("f1", 0, 1))
        for kw, m in JR_APPLY_ERRORS.values()
    ]


def _synthetic_lesion() -> list:
    L = partial(P.SyntheticLesionTransform, run_seed=0)
    outs = [
        apply(
            L(**kw),
            lesion_entries(target="target" in kw.get("keys", ())),
            given=lesion_given(kw, c, u, z),
        )
        for kw, c, u, z in LESION_CASES.values()
    ]
    for jitter in (0.0, 0.5):
        outs += native_draws(lambda j=jitter: L(run_seed=2, intensity_jitter=j), lesion_entries)
    outs += [apply(L(run_seed=2), lesion_entries())]
    return outs + [error(lambda kw=kw: L(**kw)) for kw in LESION_BAD]


CASES = {"joint_rotation": _joint_rotation, "synthetic_lesion": _synthetic_lesion}
