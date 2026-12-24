"""MRF rotated-spiral simulator: schedules, the transform, and its production reach."""

from __future__ import annotations

import math

import pytest
import torch

from tests.utils.tkbn_oracle import needs_tkbn, require_tkbn

tio = pytest.importorskip("spectramr.data.plane")

from spectramr.data.chain.registry import build_transform, get_transform  # noqa: E402
from spectramr.data.plane.project.spiral_trajectory_sim import MRFSpiralTrajectorySimulation, rotation_angles  # noqa: E402
from spectramr.infrastructure.physics.trajectories import SPIRAL_GOLDEN_ANGLE  # noqa: E402


ARM_LINEAR = "experiments/inprogress/mrf_2026/ablations/idea_1_linear_rotation_schedule.yaml"
ARM_GOLDEN = "experiments/inprogress/mrf_2026/idea_1_spatiotemporal_mrf_recon.yaml"
ARM_IDEA2 = "experiments/inprogress/mrf_2026/ablations/idea_2_extra_wide_diffusion.yaml"


def _subject(size: int = 32) -> tio.Subject:
    img = torch.zeros(1, size, size, 1)
    img[:, size // 4 : 3 * size // 4, size // 3 : 2 * size // 3, :] = 1.0
    return tio.Subject(input=tio.ScalarImage(tensor=img))


def _sim(schedule: str, frames: int = 6, **kw) -> MRFSpiralTrajectorySimulation:
    return build_transform(
        "mrf_spiral_trajectory_sim",
        schedule=schedule,
        n_timepoints=100,
        seed=7,
        frames_per_input=frames,
        n_interleaves=8,
        **kw,
    )


def test_schedules_follow_their_definitions():
    golden = rotation_angles("golden_angle", 5, 48, 0)
    linear = rotation_angles("linear", 5, 48, 0)
    assert torch.allclose(golden[1].double(), torch.tensor(SPIRAL_GOLDEN_ANGLE).double(), atol=1e-6)
    assert torch.allclose(linear, torch.arange(5) * (2 * math.pi / 48), atol=1e-6)
    r1, r2 = rotation_angles("random", 50, 48, 3), rotation_angles("random", 50, 48, 3)
    assert torch.equal(r1, r2)
    assert not torch.equal(r1, rotation_angles("random", 50, 48, 4))


@needs_tkbn
def test_unknown_schedule_raises():
    with pytest.raises(ValueError, match="schedule"):
        rotation_angles("spiral_out", 4, 48, 0)
    with pytest.raises(ValueError, match="schedule"):
        _sim("spiral_out")


@needs_tkbn
def test_frames_beyond_schedule_raise():
    with pytest.raises(ValueError, match="frames_per_input"):
        _sim("linear", frames=101)




@needs_tkbn
def test_schedule_changes_the_simulated_input():
    outs = {s: _sim(s)(_subject())["input"].data for s in ("golden_angle", "linear")}
    assert outs["golden_angle"].shape == (1, 32, 32, 1)
    assert not torch.allclose(outs["golden_angle"], outs["linear"], atol=1e-3)




def test_registry_entry_declares_its_effect():
    entry = get_transform("mrf_spiral_trajectory_sim")
    assert entry.modifies == ("input",)
    assert set(entry.cls.RUN_BLOCK_KWARGS) == {"schedule", "n_timepoints", "seed"}


@needs_tkbn
def test_production_path_builds_the_simulator_from_the_mrf_block():
    """Arm YAML -> TrainingSettings -> transform config -> both chains carry the simulator."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings
    from spectramr.data.chain.chain_plan import build_transform_chain

    schedules = {}
    for arm in (ARM_LINEAR, ARM_GOLDEN):
        cfg = chain_config_from_settings(TrainingSettings.from_yaml(arm))
        for role in ("train", "val"):
            sims = [
                t
                for t in build_transform_chain(cfg, role).transforms
                if isinstance(t, MRFSpiralTrajectorySimulation)
            ]
            assert len(sims) == 1
        schedules[arm] = sims[0].schedule
        out = sims[0](_subject())
        assert out["input"].data.shape == (1, 32, 32, 1)
    assert schedules == {ARM_LINEAR: "linear", ARM_GOLDEN: "golden_angle"}

    idea2 = chain_config_from_settings(TrainingSettings.from_yaml(ARM_IDEA2))
    assert not any(name == "mrf_spiral_trajectory_sim" for name, _ in idea2.extra_transforms)
