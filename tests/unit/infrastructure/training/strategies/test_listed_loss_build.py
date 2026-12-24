"""Loss-list ``kwargs:`` reach the terms built by VF-ADMM, distillation and motion-meta."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.loss import LossConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.listed_loss_build import build_listed_losses
from spectramr.infrastructure.training.strategies.vf_admm_strategy import ConcreteVFADMMStrategy

_CPU = torch.device("cpu")


def _losses(*entries: dict) -> LossConfigSchema:
    return LossConfigSchema(image_losses=list(entries), policy={"output_domain": "image"})


def _ctor_state(module: torch.nn.Module) -> dict:
    return {k: v for k, v in vars(module).items() if not k.startswith("_")}


@pytest.mark.unit
@pytest.mark.parametrize(
    "names",
    [("l1", "ssim", "hfen", "marker_corruption"), ("marker_prior", "marker_corruption")],
)
def test_without_an_entry_the_terms_are_built_as_before(names: tuple[str, ...]) -> None:
    from spectramr.models.losses.registry import create_loss

    fixed = {"marker_prior": {"lambda_prior": 1.0}}
    built = build_listed_losses(_losses(), names, _CPU, fixed)
    for name in names:
        assert _ctor_state(built[name]) == _ctor_state(create_loss(name, **fixed.get(name, {})))


@pytest.mark.unit
def test_a_listed_kwarg_reaches_the_term_and_changes_its_value() -> None:
    g = torch.Generator().manual_seed(0)
    pred, target = torch.randn(1, 2, 8, 8, generator=g), torch.randn(1, 2, 8, 8, generator=g)
    plain = build_listed_losses(_losses(), ("ssim",), _CPU)["ssim"]
    tuned = build_listed_losses(
        _losses({"name": "ssim", "kwargs": {"window_size": 5}}), ("ssim",), _CPU
    )["ssim"]
    assert tuned.window_size == 5 and plain.window_size != 5
    assert not torch.allclose(plain(pred, target), tuned(pred, target))


@pytest.mark.unit
def test_a_listed_kwarg_reaches_marker_corruption() -> None:
    entry = {"name": "marker_corruption", "kwargs": {"lambda_consistency": 0.7}}
    built = build_listed_losses(_losses(entry), ("marker_corruption",), _CPU)
    assert built["marker_corruption"].lambda_consistency == 0.7


@pytest.mark.unit
def test_an_unknown_kwarg_raises_naming_loss_and_key() -> None:
    with pytest.raises(ConfigurationError, match=r"'l1'.*\['bogus'\]"):
        build_listed_losses(_losses({"name": "l1", "kwargs": {"bogus": 1}}), ("l1",), _CPU)


@pytest.mark.unit
def test_a_kwarg_the_strategy_fixes_raises() -> None:
    entry = {"name": "marker_prior", "kwargs": {"lambda_prior": 5.0}}
    with pytest.raises(ConfigurationError, match=r"marker_prior.*\['lambda_prior'\].*fixed"):
        build_listed_losses(
            _losses(entry), ("marker_prior",), _CPU, ConcreteVFADMMStrategy.fixed_loss_kwargs
        )


@pytest.mark.unit
def test_the_vf_admm_stamp_shows_the_fixed_kwargs() -> None:
    # provenance.py stamps this ClassVar as losses.strategy_fixed_kwargs.
    assert ConcreteVFADMMStrategy.fixed_loss_kwargs == {"marker_prior": {"lambda_prior": 1.0}}


@pytest.mark.unit
def test_vf_admm_setup_builds_its_terms_from_the_entries(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies import vf_admm_strategy as mod

    monkeypatch.setattr(mod, "build_simulator_from_config", lambda *a, **k: None)
    s = mod.ConcreteVFADMMStrategy.__new__(mod.ConcreteVFADMMStrategy)
    s.device = _CPU
    entry = {"name": "marker_corruption", "kwargs": {"lambda_l1": 3.0}}
    s.config = SimpleNamespace(losses=_losses(entry))
    s._setup_strategy_specific_components()
    assert s.loss_marker.lambda_l1 == 3.0 and s.loss_marker_prior.lambda_prior == 1.0
