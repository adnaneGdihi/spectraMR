"""ContrastivePretrainingStrategy: resolved from loaded settings, one step, knobs reach the loss."""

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
from spectramr.infrastructure.training.strategies.contrastive_pretraining_strategy import (
    ContrastivePretrainingStrategy,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from tests.utils.weight_table_stub import weight_table

_FIXTURE = Path(__file__).parents[4] / "_fixtures" / "minimal_settings" / "mae.yaml"
_BLOCK = {"temperature": 0.2, "projection_dim": 8}


def _settings(tmp_path: Path, entries: tuple = (), **block: object) -> TrainingSettings:
    raw = yaml.safe_load(_FIXTURE.read_text())
    if entries:
        raw.setdefault("losses", {})["latent_losses"] = list(entries)
        raw["losses"]["policy"] = {"output_domain": "latent"}
    raw["training"]["strategy_class"] = "contrastive"
    raw["training"]["contrastive"] = {**_BLOCK, **block}
    path = tmp_path / "contrastive.yaml"
    path.write_text(yaml.safe_dump(raw))
    return TrainingSettings.from_yaml(str(path))


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 6, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x))


def _strategy(settings: TrainingSettings) -> ContrastivePretrainingStrategy:
    torch.manual_seed(0)
    gen = _Encoder()
    cls = ContrastivePretrainingStrategy
    s = object.__new__(cls)
    s.loop_state = LoopState()
    s._loss_weight_table = weight_table({"contrastive": 1.0})
    s.config, s.device, s.logging_service = settings, torch.device("cpu"), None
    s.env = SimpleNamespace(generator=gen, opt_g=torch.optim.SGD(gen.parameters(), lr=0.1))
    s._owned_modules, s._owned_wrappers = {}, {}
    with patch.object(cls.__bases__[0], "__init__", lambda *a, **k: None):
        cls.__init__(s, env=s.env)
    return s


def _loss(s: ContrastivePretrainingStrategy, seed: int = 1) -> torch.Tensor:
    torch.manual_seed(seed)
    out = s._compute_losses_impl(torch.randn(4, 1, 16, 16), None, 0)
    assert set(out) == {"g_total_loss", "loss_contrastive"}
    return out["g_total_loss"]


def test_the_factory_resolves_contrastive_from_loaded_settings(tmp_path: Path) -> None:
    cls = TrainingStrategyFactory().get_strategy_class(_settings(tmp_path))
    assert cls is ContrastivePretrainingStrategy
    assert cls.capabilities.paradigm == "contrastive"


def test_unknown_knob_and_absent_block_raise(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        _settings(tmp_path, tau=0.1)
    settings = _settings(tmp_path)
    object.__setattr__(settings.training, "contrastive", None)
    with pytest.raises(ValueError, match=r"training\.contrastive"):
        _strategy(settings)


def test_a_step_gives_a_finite_loss_and_trains_encoder_and_head(tmp_path: Path) -> None:
    s = _strategy(_settings(tmp_path))
    loss = _loss(s)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in s.env.generator.parameters()
    )
    assert all(p.grad is not None for p in s._head.parameters())
    assert s._head.net[0].weight in {q for g in s.env.opt_g.param_groups for q in g["params"]}
    assert s._head.net[-1].out_features == 8


def test_the_loss_is_nt_xent_over_two_views_of_the_same_image(tmp_path: Path) -> None:
    s = _strategy(_settings(tmp_path))
    _loss(s)
    z = torch.randn(8, 8)  # rows i and i + 4 are the two views of image i
    labels = torch.arange(4).repeat(2)
    sim = nn.functional.normalize(z, dim=1) @ nn.functional.normalize(z, dim=1).T / 0.2
    sim.fill_diagonal_(float("-inf"))
    positive = (torch.arange(8) + 4) % 8
    expected = nn.functional.cross_entropy(sim, positive)
    assert torch.allclose(s._nt_xent(z, labels=labels), expected, atol=1e-5)


@pytest.mark.parametrize("knob, value", [("temperature", 1.0), ("projection_dim", 32)])
def test_knobs_reach_the_loss(tmp_path: Path, knob: str, value: float) -> None:
    base = _loss(_strategy(_settings(tmp_path)))
    changed = _loss(_strategy(_settings(tmp_path, **{knob: value})))
    assert not torch.allclose(base, changed)


def test_a_listed_contrastive_entry_without_kwargs_builds_what_the_block_declares(
    tmp_path: Path,
) -> None:
    listed = _strategy(_settings(tmp_path, ({"name": "contrastive", "weight": 1.0},)))
    alone = _strategy(_settings(tmp_path))
    assert listed._nt_xent.temperature == alone._nt_xent.temperature == 0.2


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"temperature": 0.5}, r"contrastive.*\['temperature'\].*fixed"),
        ({"bogus": 1}, r"contrastive.*\['bogus'\].*\['temperature'\]"),
    ],
)
def test_a_listed_kwarg_is_refused_not_dropped(tmp_path: Path, kwargs: dict, match: str) -> None:
    from spectramr.domain.exceptions import ConfigurationError

    entry = {"name": "contrastive", "weight": 1.0, "kwargs": kwargs}
    with pytest.raises(ConfigurationError, match=match):
        _strategy(_settings(tmp_path, (entry,)))


def test_the_fixed_kwargs_are_declared_for_the_provenance_stamp() -> None:
    assert set(ContrastivePretrainingStrategy.fixed_loss_kwargs["contrastive"]) == {"temperature"}
