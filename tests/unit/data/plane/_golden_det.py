"""``project+`` goldens of the deterministic stages: ``NormalizeTransform``, ``GraphEncodingTransform``,
``BundleMultiEcho``, ``HardwareUnwarp``, ``MRFSpiralTrajectorySimulation``. Inputs live here so
``test_golden_inputs_owner.py`` runs the same ones through the Python owners."""

from __future__ import annotations

import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch

import spectramr.data.plane as T
import spectramr.data.plane.project as P
from tests.unit.data.plane._golden_common import apply, error
from tests.utils import nifti_fixture as nii

# --- NormalizeTransform ---------------------------------------------------------------------
NORM_DTYPES = (torch.float32, torch.float64, torch.int16, torch.int64)
NORM_PAIRS = ((0.1, 0.3), (-7.25, 3.0), (1e-30, 1e30), (0.0, 0.0))


def norm_x(dtype):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 7, 5, generator=g, dtype=torch.float64) * 1e3
    x[0, 0, :4] = torch.tensor([float("nan"), float("inf"), -0.0, 0.0], dtype=torch.float64)
    return x.to(dtype)


NORM_REFUSED = {
    "float16": lambda: P.NormalizeTransform(0.0, 1.0)(torch.ones(2, dtype=torch.float16)),
    "complex64": lambda: P.NormalizeTransform(0.0, 1.0)(torch.ones(2, dtype=torch.complex64)),
    "grad": lambda: P.NormalizeTransform(0.0, 1.0)(torch.ones(2, requires_grad=True)),
}

# --- GraphEncodingTransform -----------------------------------------------------------------
GRAPH_SHAPE = (2, 6, 5, 3)


def graph_entries(dtype=torch.float32, fid: str = "f1") -> dict:
    x = ((torch.arange(2 * 6 * 5 * 3) % 13).to(dtype).reshape(GRAPH_SHAPE) * 0.5) - 2
    return {"kspace": ("scalar", x), "file_id": fid}


GRAPH_INPUTS = {
    "complex64": lambda: torch.complex(
        torch.arange(180.0).reshape(GRAPH_SHAPE), -torch.arange(180.0).reshape(GRAPH_SHAPE)
    ),
    "int32": lambda: torch.arange(180, dtype=torch.int32).reshape(GRAPH_SHAPE),
    "int64": lambda: torch.arange(180, dtype=torch.int64).reshape(GRAPH_SHAPE),
}
GRAPH_BAD = ({"max_nodes": 0}, {"k_neighbors": 0}, {"max_nodes": True})

# --- BundleMultiEcho ------------------------------------------------------------------------
ECHO_CASES = {
    "float32": {"shape": (6, 5, 4), "dtype": np.float32},
    "int16": {"shape": (6, 5, 4), "dtype": np.int16},
    "uint8": {"shape": (3, 7, 2), "dtype": np.uint8},
    "float64": {"shape": (6, 5, 4), "dtype": np.float64},
    "scaled": {"shape": (6, 5, 4), "dtype": np.int16, "scale": (2.5, -1.25)},
    "gzip": {"shape": (6, 5, 4), "dtype": np.int16, "suffix": ".nii.gz"},
    "4d": {"shape": (3, 5, 4, 2), "dtype": np.float32},
}
#: (te, channels, validate_metadata) without sibling files
ECHO_NO_SIBLINGS = (
    ([1.0, 2.0], 2, True),
    (None, 3, True),
    ([1.0], 3, False),
    ((1.0, 2.0), 3, True),
)


def write_echo(root, shape, dtype, seed, scale=None, suffix=".nii") -> str:
    g = np.random.default_rng(seed)
    x = (g.random(shape) * 300 - 100).astype(dtype)
    img = nii.Nifti1Image(x, np.diag([1.0, 1.5, 2.0, 1.0]))
    if scale is not None:
        img.header.set_slope_inter(*scale)
    out = Path(root) / f"sub-01_echo-{seed}_T2w{suffix}"
    nii.save(img, out)
    return str(out)


def echo_entries(paths, te=None, channels=1) -> dict:
    x = torch.rand(channels, 4, 5, 3, generator=torch.Generator().manual_seed(0))
    e = {"input": ("scalar", x), "sibling_echo_paths": list(paths) if paths else None, "name": "s"}
    if te is not None:
        e["acquisition_metadata"] = {"TE": te}
    return e


def echo_te(case: str):
    return None if case == "4d" else [10.0, 20.0, 30.0]


# --- HardwareUnwarp -------------------------------------------------------------------------
HW_AFFINE = np.array(
    [[1.9, 0.2, 0.0, -4.0], [-0.15, 1.4, 0.1, 3.0], [0.0, -0.1, 2.5, -6.0], [0.0, 0, 0, 1]]
)
HW_DTYPES = (torch.float32, torch.complex64, torch.float64, torch.complex128)
HW_SHAPES = ((2, 5, 4, 6), (1, 3, 7, 2))
HW_APPLY_ERRORS = {
    "thin": ({}, {"input": ("scalar", torch.ones(1, 1, 4, 5))}),
    "missing": ({"image_key": "target"}, {"input": ("scalar", torch.ones(1, 3, 4, 5))}),
    "int64": ({}, {"input": ("scalar", torch.ones(1, 3, 4, 5, dtype=torch.int64))}),
}


def hw_artifact(root, held: bool = False, max_degree: int = 3) -> str:
    from spectramr.data.hardware_warp_artifacts import identity_artifact, write_artifact

    if held:
        a = identity_artifact(
            min_degree=2,
            max_degree=2,
            ball_radius_mm=50.0,
            basis_points_per_axis=4,
            unit_id="u",
            software_version="v",
        )
        a["held_out"] = {
            "subject_id": "s9",
            "n_pairs": 1,
            "n_points": 10,
            "rms_before_mm": 1.0,
            "rms_predicted_mm": 0.5,
            "rms_after_mm": 0.4,
        }
        return str(write_artifact(a, Path(root) / "held.json"))
    a = identity_artifact(
        min_degree=2,
        max_degree=max_degree,
        ball_radius_mm=60.0,
        basis_points_per_axis=6,
        unit_id="unit",
        software_version="v1",
        center_mm=(1.0, -2.0, 3.0),
    )
    n = len(a["coeffs"])
    a["coeffs"] = [40.0 * (i + 1) * (-1) ** i / n for i in range(n)]
    name = "warp.json" if max_degree == 3 else f"warp{max_degree}.json"
    return str(write_artifact(a, Path(root) / name))


def hw_entries(dtype=torch.float32, shape=(2, 5, 4, 6)) -> dict:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.randn(shape, generator=g, dtype=torch.float64))
    return {"input": ("scalar", x.to(dtype)), "target": ("scalar", x.real.float())}


def hw_build(entries: dict, tio=T):
    """``entries`` as scalar images on the non-diagonal ``HW_AFFINE``."""
    return tio.Subject(
        {
            k: tio.ScalarImage(tensor=v[1].clone(), affine=HW_AFFINE.copy())
            for k, v in entries.items()
        }
    )


# --- MRFSpiralTrajectorySimulation ----------------------------------------------------------
SPIRAL_KW = {"schedule": "golden_angle", "n_timepoints": 20, "seed": 3, "frames_per_input": 6}
SPIRAL_ARM = {"n_timepoints": 48, "frames_per_input": 12, "n_interleaves": 48}
#: name -> (kw over SPIRAL_KW, shape, dtype)
SPIRAL_CASES = {
    "golden": ({}, (1, 32, 28, 2), torch.float32),
    "linear": ({"schedule": "linear", "n_interleaves": 12}, (2, 24, 24, 1), torch.float32),
    "random": (
        {"schedule": "random", "frames_per_input": 3, "dcf_iterations": 4},
        (1, 32, 28, 2),
        torch.float32,
    ),
    "arm_linear": ({**SPIRAL_ARM, "schedule": "linear"}, (1, 64, 64, 1), torch.float32),
    "f64": ({}, (1, 32, 28, 2), torch.float64),
    "c64": ({}, (1, 32, 28, 2), torch.complex64),
}
SPIRAL_BAD = (
    {"schedule": "spin"},
    {"n_timepoints": 0},
    {"seed": None},
    {"frames_per_input": 21},
    {"dcf_iterations": 0},
)


def spiral_entries(shape=(1, 32, 28, 2), dtype=torch.float32, target=False) -> dict:
    g = torch.Generator().manual_seed(1)
    x = torch.rand(shape, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.rand(shape, generator=g, dtype=torch.float64))
    e = {"input": ("scalar", x.to(dtype))}
    if target:
        e["target"] = ("scalar", torch.full(shape, 7.0))
    return e


# --- the digest cases -----------------------------------------------------------------------
def _normalize() -> list:
    outs = [P.NormalizeTransform(m, s)(norm_x(d)) for d in NORM_DTYPES for m, s in NORM_PAIRS]
    outs.append(P.NormalizeTransform(1.0, 2.0)(norm_x(torch.float32).transpose(0, 2)).contiguous())
    return outs + [error(f) for f in NORM_REFUSED.values()]


def _graph() -> list:
    G = partial(P.GraphEncodingTransform, run_seed=0)
    outs = [
        apply(G(max_nodes=10**6, normalize_coords=n), graph_entries(d))
        for d in (torch.float32, torch.float64)
        for n in (True, False)
    ]
    outs += [
        apply(G(max_nodes=10**6), {"kspace": ("scalar", m()), "file_id": "f1"})
        for m in GRAPH_INPUTS.values()
    ]
    outs += [apply(G(max_nodes=16, run_seed=2), graph_entries(), scope=("f1", 0, 1))]
    outs += [
        apply(G(max_nodes=16), graph_entries()),
        apply(G(max_nodes=16), graph_entries(fid=""), scope=("f1", 0, 1)),
    ]
    return outs + [error(lambda kw=kw: G(**kw)) for kw in GRAPH_BAD]


def _multi_echo() -> list:
    from spectramr.data.precision import PrecisionPlan, configure_precision

    outs = []
    with tempfile.TemporaryDirectory() as root:
        for case, spec in sorted(ECHO_CASES.items()):
            d = Path(root) / case
            d.mkdir()
            paths = [write_echo(d, seed=k + 1, **spec) for k in range(3)]
            outs.append(apply(P.BundleMultiEcho(), echo_entries(paths, echo_te(case)), root=root))
        for te, ch, validate in ECHO_NO_SIBLINGS:
            outs.append(
                apply(P.BundleMultiEcho(validate_metadata=validate), echo_entries(None, te, ch))
            )
        d = Path(root) / "errors"
        d.mkdir()
        two = [write_echo(d, (6, 5, 4), np.float32, seed=k + 1) for k in range(2)]
        outs.append(apply(P.BundleMultiEcho(), echo_entries(two, te=[1.0, 2.0, 3.0]), root=root))
        bad = [two[0], write_echo(d, (6, 4, 4), np.float32, 9)]
        outs.append(apply(P.BundleMultiEcho(), echo_entries(bad), root=root))
        try:
            configure_precision(PrecisionPlan(mode="double"))
            d = Path(root) / "double"
            d.mkdir()
            ints = [write_echo(d, (6, 5, 4), np.int16, seed=k + 1) for k in range(2)]
            outs.append(apply(P.BundleMultiEcho(), echo_entries(ints), root=root))
            scaled = [write_echo(d, (6, 5, 4), np.int16, seed=7, scale=(2.0, 0.0))]
            outs.append(apply(P.BundleMultiEcho(), echo_entries(scaled), root=root))
        finally:
            configure_precision(PrecisionPlan())
    return outs


def _hardware_unwarp() -> list:
    outs = []
    with tempfile.TemporaryDirectory() as root:
        art = hw_artifact(root)
        for shape in HW_SHAPES:
            for d in HW_DTYPES:
                for jac in (False, True):
                    stage = P.HardwareUnwarp(art, apply_jacobian=jac, chunk_size=17)
                    outs.append(apply(stage, hw_entries(d, shape), root=root, build_with=hw_build))
        held = hw_artifact(root, held=True)
        outs += [
            error(lambda: P.HardwareUnwarp(held)).replace(root, "<tmp>"),
            error(lambda: P.HardwareUnwarp(art, chunk_size=0)).replace(root, "<tmp>"),
        ]
        for kw, e in HW_APPLY_ERRORS.values():
            outs.append(apply(P.HardwareUnwarp(art, **kw), e, root=root))
        half = {"input": ("scalar", torch.ones(1, 3, 4, 5, dtype=torch.float16))}
        outs.append(apply(P.HardwareUnwarp(art), half, root=root))
        # Degree 4: the highest whose basis is node-stable; degree 5 is refused by name.
        art4 = hw_artifact(root, max_degree=4)
        for d in (torch.float32, torch.float64):
            stage = P.HardwareUnwarp(art4, apply_jacobian=True, chunk_size=17)
            outs.append(apply(stage, hw_entries(d), root=root, build_with=hw_build))
        art5 = hw_artifact(root, max_degree=5)
        outs.append(error(lambda: P.HardwareUnwarp(art5)).replace(root, "<tmp>"))
    return outs


def _spiral() -> list:
    M = P.MRFSpiralTrajectorySimulation
    outs = [
        apply(M(**{**SPIRAL_KW, **kw}), spiral_entries(shape, d))
        for kw, shape, d in SPIRAL_CASES.values()
    ]
    outs.append(apply(M(**SPIRAL_KW), spiral_entries(target=True)))
    return outs + [error(lambda kw=kw: M(**{**SPIRAL_KW, **kw})) for kw in SPIRAL_BAD]


CASES = {
    "normalize_transform": _normalize,
    "graph_encoding": _graph,
    "multi_echo": _multi_echo,
    "hardware_unwarp": _hardware_unwarp,
    "spiral_trajectory_sim": _spiral,
}
