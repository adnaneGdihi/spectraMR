"""The one teacher EMA: the strategies that own a teacher update it exactly as the reference loop."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.infrastructure.training.strategies.jepa_strategy import JEPAStrategy
from spectramr.infrastructure.training.strategies.multi_contrast_contrastive_strategy import (
    MultiContrastContrastiveStrategy,
)
from spectramr.infrastructure.training.strategies.ssl_views import ema_update
from spectramr.infrastructure.training.strategies.vf_consistency_distillation_strategy import (
    VFConsistencyDistillationStrategy,
)

_M = 0.996


def _pair() -> tuple[nn.Module, nn.Module]:
    torch.manual_seed(0)
    student = nn.Sequential(nn.Conv2d(2, 3, 3), nn.BatchNorm2d(3), nn.Linear(4, 4))
    teacher = deepcopy(student).requires_grad_(False)
    with torch.no_grad():
        for t in (*student.parameters(), *student.buffers()):
            t.add_(1 if not t.is_floating_point() else torch.randn_like(t))
    return teacher, student


def _jepa(teacher: nn.Module, student: nn.Module) -> None:
    s = object.__new__(JEPAStrategy)
    vars(s).update(env=SimpleNamespace(generator=student), _target_encoder=teacher, momentum=_M)
    s._ema_update()


def _contrastive(teacher: nn.Module, student: nn.Module) -> None:
    s = object.__new__(MultiContrastContrastiveStrategy)
    vars(s).update(env=SimpleNamespace(generator=student), _target_encoder=teacher)
    vars(s).update(_momentum=_M, _step=5, _warmup_steps=5)
    s._ema_update()


def _consistency(teacher: nn.Module, student: nn.Module) -> None:
    s = object.__new__(VFConsistencyDistillationStrategy)
    vars(s).update(_ema_teacher=teacher, _knob=lambda _name: _M)
    s._update_ema(student)


@pytest.mark.parametrize(
    ("update", "copies_buffers"),
    [(_jepa, False), (_contrastive, False), (_consistency, True)],
)
def test_a_strategys_teacher_equals_the_per_parameter_reference(
    update: Callable[[nn.Module, nn.Module], None], copies_buffers: bool
) -> None:
    teacher, student = _pair()
    params = [t * _M for t in teacher.parameters()]
    for p, s in zip(params, student.parameters(), strict=True):
        p.add_(s.detach(), alpha=1 - _M)
    buffers = [b.clone() for b in (student if copies_buffers else teacher).buffers()]
    update(teacher, student)
    assert all(map(torch.equal, teacher.parameters(), params))
    assert all(map(torch.equal, teacher.buffers(), buffers))


def test_a_teacher_with_another_parameter_count_is_refused() -> None:
    """PLANTED: a non-strict zip would leave the unpaired tail frozen."""
    teacher, student = _pair()
    with pytest.raises(RuntimeError, match="EMA pairs"):
        ema_update([teacher], [nn.Sequential(student, nn.Linear(2, 2))], _M)
