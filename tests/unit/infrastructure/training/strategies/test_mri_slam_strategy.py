"""MRI-SLAM: the validation re-run reads trajectory state and never creates or advances it."""

from __future__ import annotations

import torch
from torch import nn

from spectramr.infrastructure.training.strategies.mri_slam_strategy import MRISLAMStrategy


def _strategy() -> MRISLAMStrategy:
    s = object.__new__(MRISLAMStrategy)
    s._traj_deltas = nn.ParameterDict()
    s._traj_running = {}
    s.env = type("Env", (), {"opt_g": None})()
    return s


def test_an_unseen_subject_under_no_grad_scores_at_zero_and_registers_nothing() -> None:
    s = _strategy()
    with torch.no_grad():
        delta = s._delta_for_subject("val_subject", 5, torch.device("cpu"))
    assert float(delta.abs().sum()) == 0.0
    assert "val_subject" not in s._traj_deltas and not s._traj_running


def test_training_registers_the_subject_delta() -> None:
    s = _strategy()
    s._delta_for_subject("train_subject", 5, torch.device("cpu"))
    assert "train_subject" in s._traj_deltas and "train_subject" in s._traj_running
