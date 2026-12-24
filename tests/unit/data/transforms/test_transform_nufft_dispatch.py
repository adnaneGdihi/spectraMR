"""The non-Cartesian and MRF-spiral loader transforms take their NUFFT from ``data.nufft_backend``."""

from __future__ import annotations

import pickle
import sys
import types

import pytest
from tests.utils.tkbn_oracle import tkbn_backend  # noqa: F401
import torch

import spectramr.data.plane as tio
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_run_blocks import _inject_nufft_backend
from spectramr.data.chain.physics_stage import _build_physics_transform
from spectramr.data.plane.project.non_cartesian import NonCartesianSimulationTransform
from spectramr.data.plane.project.spiral_trajectory_sim import MRFSpiralTrajectorySimulation
from spectramr.infrastructure.physics.nufft import dispatch
from spectramr.infrastructure.physics.trajectories import TrajectoryFactory
from tests.utils.tkbn_oracle import require_tkbn

pytestmark = pytest.mark.usefixtures("tkbn_backend")


SIZE = 24


def _subject() -> tio.Subject:
    g = torch.Generator().manual_seed(3)
    return tio.Subject(input=tio.ScalarImage(tensor=torch.rand(1, SIZE, SIZE, 2, generator=g)))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


def _nc(backend: str) -> NonCartesianSimulationTransform:
    return NonCartesianSimulationTransform(
        pattern="radial", acceleration=4.0, nufft_backend=backend
    )


def _spiral(backend: str) -> MRFSpiralTrajectorySimulation:
    return MRFSpiralTrajectorySimulation(
        schedule="golden_angle",
        n_timepoints=50,
        seed=7,
        frames_per_input=4,
        n_interleaves=8,
        nufft_backend=backend,
    )






@pytest.mark.differential
@pytest.mark.parametrize("make", [_nc, _spiral])
def test_native_agrees_with_the_transition_backend_and_pickles(make) -> None:
    pytest.importorskip("spectramr_io")
    require_tkbn()
    ref = make(dispatch.TRANSITION)(_subject())["input"].data
    t = make("native")
    got = t(_subject())["input"].data
    assert t.nufft_backend == "native" and _rel(got, ref) < 2e-3
    assert pickle.loads(pickle.dumps(t)).nufft_backend == "native"  # loader workers pickle it


def test_the_chain_hands_data_nufft_backend_to_the_transforms() -> None:
    stage = _build_physics_transform(
        TransformChainConfig(
            trajectory_type="radial", patch_size=(SIZE, SIZE, 1), nufft_backend="native"
        )
    )
    assert stage.nufft_backend == "native"
    data = types.SimpleNamespace(nufft_backend="native")
    assert _inject_nufft_backend("s", MRFSpiralTrajectorySimulation, {}, data) == {
        "nufft_backend": "native"
    }
    assert _inject_nufft_backend("n", tio.RandomFlip, {}, data) == {}
    with pytest.raises(ValueError, match="data block stays its one owner"):
        _inject_nufft_backend("s", MRFSpiralTrajectorySimulation, {"nufft_backend": "cuda"}, data)


@pytest.mark.parametrize("make", [_nc, _spiral])
def test_refusals(make, monkeypatch) -> None:
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        make("auto")


def test_the_plane_twins_take_the_injected_name() -> None:
    pytest.importorskip("spectramr_io")
    from spectramr.data.plane.project.non_cartesian import NonCartesianSimulationTransform as NcTwin
    from spectramr.data.plane.project.spiral_trajectory_sim import (
        MRFSpiralTrajectorySimulation as SpiralTwin,
    )

    kw = {"schedule": "golden_angle", "n_timepoints": 50, "seed": 7, "frames_per_input": 4}
    assert NcTwin(pattern="radial", nufft_backend="native").nufft_backend == "native"
    assert SpiralTwin(**kw, nufft_backend="native").nufft_backend == "native"
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        NcTwin(pattern="radial", nufft_backend="auto")
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        SpiralTwin(**kw, nufft_backend="auto")
