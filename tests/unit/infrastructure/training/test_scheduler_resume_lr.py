"""A resumed run's next update uses the LR an uninterrupted run would, in warm-up and cosine.

``MonotoneCosineLR.load_state_dict`` writes its own LR at its own step, which inside the
warm-up wrapper is still t=0 (the base LR); C0 resumed at step 7500 made its first update at
5.0e-5 instead of 2.433e-5. The optimizer and scheduler come from the production builders on a
stand-in parameter list, and are restored in the resume order (optimizer, then scheduler).
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.builders.optimization_builder import OptimizationBuilder
from spectramr.infrastructure.training.scheduler_system import load_scheduler_state

REPO = Path(__file__).resolve().parents[4]
ARMS = {
    "c0": REPO / "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml",
    "c5": REPO / "experiments/inprogress/kspace_filling/phase5_transformers/experiment_11_c5.yaml",
}
STEPS = (0, 7500, 15000, 15750, 50000)


@pytest.fixture(scope="module", params=sorted(ARMS))
def arm(request) -> TrainingSettings:
    return TrainingSettings.from_yaml(str(ARMS[request.param]))


def _build(cfg: TrainingSettings):
    # Linear's bias falls under weight_decay_exclude, so this is the real two-group AdamW.
    stand_in = torch.nn.Linear(2, 2)
    opts, scheds, _ = (
        OptimizationBuilder(cfg, models={"generator": stand_in})
        .build_optimizers()
        .build_schedulers()
        .build()
    )
    return opts["opt_g"], scheds["opt_g"]


def _lrs(opt) -> list[float]:
    return [g["lr"] for g in opt.param_groups]


def test_resume_applies_the_uninterrupted_lr_in_both_phases(arm) -> None:
    opt, sched = _build(arm)
    assert len(opt.param_groups) == 2
    assert getattr(sched, "warmup_steps", 0) > 0
    reference: dict[int, list[float]] = {}
    saved: dict[int, tuple[dict, dict]] = {}
    for step in range(max(STEPS) + 2):
        reference[step] = _lrs(opt)
        if step in STEPS:
            saved[step] = (copy.deepcopy(opt.state_dict()), copy.deepcopy(sched.state_dict()))
        sched.step()

    for step in STEPS:
        opt2, sched2 = _build(arm)
        opt2.load_state_dict(saved[step][0])
        load_scheduler_state(sched2, saved[step][1], "opt_g")
        assert _lrs(opt2) == pytest.approx(reference[step], rel=1e-12), f"next update at {step}"
        sched2.step()
        assert _lrs(opt2) == pytest.approx(reference[step + 1], rel=1e-12), f"update {step + 1}"


def test_the_last_warmup_step_resumes_at_the_warmup_end_lr(arm) -> None:
    opt, sched = _build(arm)
    for _ in range(sched.warmup_steps):
        sched.step()
    opt2, sched2 = _build(arm)
    opt2.load_state_dict(opt.state_dict())
    load_scheduler_state(sched2, sched.state_dict(), "opt_g")
    peak = float(arm.optimization.optimizer.learning_rate)
    assert _lrs(opt2) == pytest.approx([peak, peak], rel=1e-12)
