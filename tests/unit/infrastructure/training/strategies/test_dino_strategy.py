"""DINOPretrainingStrategy: resolved from loaded settings, one student step, knobs reach the loss."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import yaml
from pydantic import ValidationError

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.dino_strategy import DINOPretrainingStrategy
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from tests.utils.weight_table_stub import weight_table

_FIXTURE = Path(__file__).parents[4] / "_fixtures" / "minimal_settings" / "mae.yaml"
_BLOCK = {
    "out_dim": 16,
    "momentum": 0.9,
    "momentum_final": 1.0,
    "momentum_steps": 10,
    "student_temperature": 0.1,
    "teacher_temperature": 0.04,
    "center_momentum": 0.9,
    "num_local_crops": 2,
}


def _settings(tmp_path: Path, **block: object) -> TrainingSettings:
    raw = yaml.safe_load(_FIXTURE.read_text())
    raw["training"]["strategy_class"] = "dino"
    raw["training"]["dino"] = {**_BLOCK, **block}
    path = tmp_path / "dino.yaml"
    path.write_text(yaml.safe_dump(raw))
    return TrainingSettings.from_yaml(str(path))


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 6, 3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(self.conv(x)))


def _strategy(settings: TrainingSettings) -> DINOPretrainingStrategy:
    torch.manual_seed(0)
    gen = _Encoder()
    s = object.__new__(DINOPretrainingStrategy)
    s.loop_state = LoopState()
    s._loss_weight_table = weight_table({"dino_centred_cross_entropy": 1.0})
    s.config, s.device, s.logging_service = settings, torch.device("cpu"), None
    s.env = SimpleNamespace(generator=gen, opt_g=torch.optim.SGD(gen.parameters(), lr=0.1))
    s._owned_modules, s._owned_wrappers = {}, {}
    with patch.object(DINOPretrainingStrategy.__bases__[0], "__init__", lambda *a, **k: None):
        DINOPretrainingStrategy.__init__(s, env=s.env)
    return s


def _loss(s: DINOPretrainingStrategy, seed: int = 1) -> torch.Tensor:
    torch.manual_seed(seed)
    out = s._compute_losses_impl(torch.randn(4, 1, 16, 16), None, 0)
    assert set(out) == {"g_total_loss", "loss_dino"}
    return out["g_total_loss"]


def test_the_factory_resolves_dino_from_loaded_settings(tmp_path: Path) -> None:
    cls = TrainingStrategyFactory().get_strategy_class(_settings(tmp_path))
    assert cls is DINOPretrainingStrategy
    assert cls.capabilities.paradigm == "dino"


def test_unknown_knob_and_absent_block_raise(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        _settings(tmp_path, student_temp=0.1)
    settings = _settings(tmp_path)
    object.__setattr__(settings.training, "dino", None)
    with pytest.raises(ValueError, match=r"training\.dino"):
        _strategy(settings)


def test_a_step_updates_the_student_only_and_the_teacher_by_ema(tmp_path: Path) -> None:
    s = _strategy(_settings(tmp_path))
    loss = _loss(s)
    assert torch.isfinite(loss)
    teacher_before = [p.clone() for p in s._teacher_encoder.parameters()]
    gen = s.env.generator
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gen.parameters())
    assert any(p.grad.abs().sum() > 0 for p in gen.parameters())
    assert all(p.grad is None for p in s._teacher_encoder.parameters())
    assert all(not p.requires_grad for p in s._teacher_encoder.parameters())
    trainable = [p for p in s._student_head.parameters() if p.requires_grad]
    assert trainable and all(p.grad is not None for p in trainable)
    assert all(p.grad is None and not p.requires_grad for p in s._teacher_head.parameters())
    assert s._student_head.net[0].weight in {
        q for g in s.env.opt_g.param_groups for q in g["params"]
    }
    s.env.opt_g.step()
    m = s._momentum()
    s._update_teacher(torch.zeros(4, 16))
    for before, after, student in zip(
        teacher_before, s._teacher_encoder.parameters(), gen.parameters(), strict=True
    ):
        assert torch.allclose(after, m * before + (1 - m) * student.detach(), atol=1e-6)
    for teacher_buf, student_buf in zip(s._teacher_encoder.buffers(), gen.buffers(), strict=True):
        assert torch.equal(teacher_buf, student_buf)


def test_centre_moves_and_the_momentum_follows_its_schedule(tmp_path: Path) -> None:
    s = _strategy(_settings(tmp_path))
    _loss(s)
    s._teacher_head.center.zero_()
    s._update_teacher(torch.ones(4, 16))
    assert torch.allclose(s._teacher_head.center, torch.full((16,), 0.1))
    assert s._momentum() > 0.9
    s._step = 10
    assert s._momentum() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "knob, value",
    [
        ("teacher_temperature", 0.5),
        ("student_temperature", 1.0),
        ("num_local_crops", 0),
    ],
)
def test_knobs_reach_the_loss(tmp_path: Path, knob: str, value: float) -> None:
    base = _loss(_strategy(_settings(tmp_path)))
    changed = _loss(_strategy(_settings(tmp_path, **{knob: value})))
    assert not torch.allclose(base, changed)


def test_the_centre_enters_the_loss(tmp_path: Path) -> None:
    s = _strategy(_settings(tmp_path))
    base = _loss(s)
    s._teacher_head.center.copy_(torch.randn(16))
    assert not torch.allclose(base, _loss(s))


def test_the_head_ends_in_a_weight_normalised_layer_with_its_gain_frozen_to_one(
    tmp_path: Path,
) -> None:
    s = _strategy(_settings(tmp_path))
    _loss(s)
    for head in (s._student_head, s._teacher_head):
        last = head.net[2]
        gain = last.parametrizations.weight.original0
        assert not gain.requires_grad
        assert torch.equal(gain, torch.ones_like(gain))
        assert torch.allclose(last.weight.norm(dim=1), torch.ones(16), atol=1e-5)
    s.env.opt_g.step()
    assert torch.equal(s._student_head.net[2].parametrizations.weight.original0, torch.ones(16, 1))


def test_the_centre_is_all_reduced_across_ranks(tmp_path: Path, monkeypatch) -> None:
    s = _strategy(_settings(tmp_path))
    _loss(s)
    s._teacher_head.center.zero_()
    calls = []

    def fake_all_reduce(t: torch.Tensor) -> None:
        calls.append(t.clone())
        t.add_(3.0)  # sum over two ranks: 1 + 3

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    s._update_teacher(torch.ones(4, 16))
    assert len(calls) == 1
    # mean over ranks = 4 / 2 = 2; centre = 0.1 * 2
    assert torch.allclose(s._teacher_head.center, torch.full((16,), 0.2))
