"""``MRFSpiralTrajectorySimulation`` against ``data/transforms/spiral_trajectory_sim.py``: the image
within ``MRF_RTOL`` of its peak (the owner's Toeplitz ``A^H D A`` against the native forward and
weighted adjoint), the target, keys, history and knob errors as the owner's."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.spiral_trajectory_sim")


#: Of the output's peak: the owner's Toeplitz against the native forward and adjoint (measured
#: 3.4e-4; the owner's own Toeplitz against its direct pair 1.6e-5).
MRF_RTOL = 2e-3
KW = {"schedule": "golden_angle", "n_timepoints": 20, "seed": 3, "frames_per_input": 6}


def _entries(shape=(1, 32, 28, 2), dtype=torch.float32) -> dict:
    g = torch.Generator().manual_seed(1)
    x = torch.rand(shape, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.rand(shape, generator=g, dtype=torch.float64))
    return {"input": ("scalar", x.to(dtype))}


def _tol(want) -> dict:
    return {"input": MRF_RTOL * float(want["input"].data.abs().max())}


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"schedule": "linear", "n_interleaves": 12},
        {"schedule": "random", "frames_per_input": 3, "dcf_iterations": 4},
    ],
    ids=["golden", "linear", "random"],
)
@pytest.mark.parametrize("shape", [(1, 32, 28, 2), (2, 24, 24, 1)])
def test_image_is_the_owners(kw: dict, shape) -> None:
    kw = {**KW, **kw}
    want = owner.MRFSpiralTrajectorySimulation(**kw)(build(owner_tio, _entries(shape)))
    got = P.MRFSpiralTrajectorySimulation(**kw)(build(T, _entries(shape)))
    assert_same(want, got, atol=_tol(want))
    assert history(got) == history(want)


#: The window the two MRF arms declare (12 of 48 interleaves) on their 128 patch and a smaller grid.
ARM = {"n_timepoints": 48, "frames_per_input": 12, "n_interleaves": 48}


@pytest.mark.parametrize("schedule", ["golden_angle", "linear", "random"])
@pytest.mark.parametrize("shape", [(1, 64, 64, 1), (1, 128, 128, 1)])
def test_the_arms_window_is_the_owners(schedule: str, shape) -> None:
    kw = {**KW, **ARM, "schedule": schedule}
    want = owner.MRFSpiralTrajectorySimulation(**kw)(build(owner_tio, _entries(shape)))
    got = P.MRFSpiralTrajectorySimulation(**kw)(build(T, _entries(shape)))
    assert_same(want, got, atol=_tol(want))
    assert history(got) == history(want)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex64], ids=["f64", "c64"])
def test_dtypes_are_the_owners(dtype) -> None:
    want = owner.MRFSpiralTrajectorySimulation(**KW)(build(owner_tio, _entries(dtype=dtype)))
    got = P.MRFSpiralTrajectorySimulation(**KW)(build(T, _entries(dtype=dtype)))
    assert_same(want, got, atol=_tol(want))


def test_an_existing_target_is_kept() -> None:
    e = {**_entries(), "target": ("scalar", torch.full((1, 32, 28, 2), 7.0))}
    want = owner.MRFSpiralTrajectorySimulation(**KW)(build(owner_tio, e))
    got = P.MRFSpiralTrajectorySimulation(**KW)(build(T, e))
    assert_same(want, got, atol=_tol(want))


@pytest.mark.parametrize(
    "kw",
    [
        {"schedule": "spin"},
        {"n_timepoints": 0},
        {"seed": None},
        {"frames_per_input": 21},
        {"dcf_iterations": 0},
    ],
)
def test_bad_knobs_raise_the_owners_error(kw: dict) -> None:
    kw = {**KW, **kw}
    with pytest.raises(ValueError) as want:
        owner.MRFSpiralTrajectorySimulation(**kw)
    with pytest.raises(ValueError) as got:
        P.MRFSpiralTrajectorySimulation(**kw)
    assert str(got.value) == str(want.value)
