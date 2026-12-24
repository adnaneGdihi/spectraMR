"""The optimizer-category ratios, read from ``optimization.optimizer.category_groups``.

The former ``model_kwargs`` spellings are refused by ``misplaced_model_kwargs``; the groups
an optimizer gets are checked by hand on a tiny module (lr, weight decay, name, members).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError
from torch import nn

from spectramr.config.schemas.optimization import OptimizationConfigSchema
from spectramr.infrastructure.training.optimizer_category_groups import (
    CATEGORY_KWARGS,
    LEGACY_RATIO_KEYS,
    require_category_parameters,
    resolve_category_ratios,
)
from spectramr.infrastructure.training.optimizer_resolution import (
    OptimizerConfigurationError,
    build_optimizer_from_spec,
    resolve_optimizer_spec,
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[4]
KAN_ARM = "experiments/inprogress/kspace_filling/ablations_kan_dual_domain/experiment_11_kan_ablation_no_csg.yaml"


def _optimization(**optimizer) -> OptimizationConfigSchema:
    return OptimizationConfigSchema(
        optimizer={"type": "adamw", "learning_rate": 1e-3, "weight_decay": 0.01, **optimizer}
    )


_ALL = {
    "kan_spline": {"lr_multiplier": 0.1, "weight_decay_multiplier": 0.5},
    "attention_gamma": {"lr_multiplier": 20},
}


def test_nothing_declared_resolves_nothing() -> None:
    assert resolve_category_ratios(_optimization().optimizer) == {}
    assert resolve_category_ratios(None) == {}
    assert set(LEGACY_RATIO_KEYS) == {
        "kan_lr_ratio",
        "kan_weight_decay_ratio",
        "attention_gamma_lr_ratio",
    }


def test_the_declared_ratios_are_the_method_kwargs() -> None:
    assert resolve_category_ratios(_optimization(category_groups=_ALL).optimizer) == {
        "kan_lr_ratio": 0.1,
        "kan_weight_decay_ratio": 0.5,
        "attention_gamma_lr_ratio": 20.0,
    }


def test_an_undeclared_multiplier_of_a_declared_category_is_one() -> None:
    new = _optimization(category_groups={"kan_spline": {"lr_multiplier": 0.1}}).optimizer
    assert resolve_category_ratios(new) == {"kan_lr_ratio": 0.1, "kan_weight_decay_ratio": 1.0}


@pytest.mark.parametrize("bad", [0, -1.0, math.inf, math.nan])
def test_a_malformed_multiplier_is_refused_at_load(bad: float) -> None:
    with pytest.raises(ValidationError):
        _optimization(category_groups={"kan_spline": {"lr_multiplier": bad}})


def test_the_schema_refuses_an_unknown_category_and_a_gamma_weight_decay() -> None:
    with pytest.raises(ValidationError):
        _optimization(category_groups={"kan": {"lr_multiplier": 0.1}})
    with pytest.raises(ValidationError, match=r"attention_gamma\.weight_decay_multiplier"):
        _optimization(category_groups={"attention_gamma": {"weight_decay_multiplier": 0.5}})
    with pytest.raises(ValidationError):
        _optimization(category_groups={"kan_spline": {"lr_ratio": 0.1}})


def test_a_method_without_the_parameter_raises() -> None:
    def groups(base_lr: float, weight_decay: float) -> list:
        return []

    require_category_parameters(groups, {})
    with pytest.raises(ValueError, match="kan_spline"):
        require_category_parameters(groups, {"kan_lr_ratio": 0.1, "kan_weight_decay_ratio": 1.0})
    with pytest.raises(ValueError, match="attention_gamma"):
        require_category_parameters(None, {"attention_gamma_lr_ratio": 20.0})


def test_category_kwargs_are_the_generator_parameters() -> None:
    import inspect

    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator as G,
    )

    params = inspect.signature(G.get_differential_lr_param_groups).parameters
    for fields in CATEGORY_KWARGS.values():
        for kwarg in fields.values():
            assert params[kwarg].default == 1.0 and params[kwarg].kind is params[kwarg].KEYWORD_ONLY


# --- the groups the optimizer receives, on a tiny module --------------------------------


def _tiny() -> nn.Module:
    """KAN spline, attention gamma, DC trust scalar and plain weights, under the generator's method."""
    from spectramr.infrastructure.physics.data_consistency import SoftDataConsistency
    from spectramr.models.blocks.attention import IdentityAtInitAttention
    from spectramr.models.blocks.kan_layer import KANLayer
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    class Tiny(nn.Module):
        get_differential_lr_param_groups = (
            KSpaceColdDiffusionGenerator.get_differential_lr_param_groups
        )

        def __init__(self) -> None:
            super().__init__()
            self.kan = KANLayer(3, 2)
            self.body = nn.Linear(2, 2)
            self.attn = IdentityAtInitAttention(nn.Conv2d(2, 2, 1))
            self.dc_layer = SoftDataConsistency(lambda_init=1.0)

    torch.manual_seed(0)
    return Tiny()


def _signature(optimizer: torch.optim.Optimizer, model: nn.Module) -> list[tuple]:
    index = {id(p): i for i, p in enumerate(model.parameters())}
    return [
        (g.get("name"), g["lr"], g["weight_decay"], [index[id(p)] for p in g["params"]])
        for g in optimizer.param_groups
    ]


def _groups(optimization: OptimizationConfigSchema) -> list[tuple]:
    model = _tiny()
    spec = resolve_optimizer_spec(optimization)
    return _signature(build_optimizer_from_spec(spec, model), model)


def test_the_tiny_groups_carry_the_declared_ratios() -> None:
    """Hand-checked expected groups."""
    got = {n: (lr, wd, m) for n, lr, wd, m in _groups(_optimization(category_groups=_ALL))}
    model = _tiny()
    index = {id(p): i for i, p in enumerate(model.parameters())}
    assert got["kan"][:2] == pytest.approx((1e-4, 0.005))
    assert got["kan"][2] == [index[id(model.kan.spline_weight)]]
    assert got["attention_gamma"][:2] == pytest.approx((2e-2, 0.01))
    assert got["attention_gamma"][2] == [index[id(model.attn.gamma)]]
    assert got["dc_trust"][:2] == (1e-3, 0.0)
    assert got[None][:2] == (1e-3, 0.01)


def test_nothing_declared_leaves_the_model_defaults() -> None:
    names = [name for name, *_ in _groups(_optimization())]
    assert names == [name for name, *_ in _groups(_optimization(category_groups=None))]


def test_a_declared_category_on_a_model_without_it_raises_at_build() -> None:
    kan = {"kan_spline": {"lr_multiplier": 0.1}}
    spec = resolve_optimizer_spec(_optimization(category_groups=kan))
    with pytest.raises(OptimizerConfigurationError, match="kan_spline"):
        build_optimizer_from_spec(spec, nn.Linear(2, 2))


def test_the_spec_stamps_the_ratios_for_the_generator_only() -> None:
    gamma = _optimization(category_groups={"attention_gamma": {"lr_multiplier": 20}})
    generator = resolve_optimizer_spec(gamma)
    critic = resolve_optimizer_spec(gamma, role="discriminator")
    assert generator.as_provenance()["category_groups"] == {"attention_gamma_lr_ratio": 20.0}
    assert critic.category_ratios == {} and "category_groups" not in critic.as_provenance()


# --- wiring: a legacy key never reaches the constructor, and the audit refuses it


def _kan_arm() -> dict:
    return yaml.safe_load((REPO / KAN_ARM).read_text())


def test_generator_kwargs_drop_the_legacy_ratios_to_their_home() -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs

    doc = _kan_arm()
    del doc["optimization"]["optimizer"]["category_groups"]
    doc["model"]["model_kwargs"].update(kan_lr_ratio=0.1, kan_weight_decay_ratio=0.1)
    owners: dict[str, str] = {}
    kwargs = resolve_generator_kwargs(TrainingSettings.settings_from_dict(doc), ssot_owners=owners)
    assert not set(LEGACY_RATIO_KEYS) & set(kwargs)
    assert (
        owners["kan_lr_ratio"] == "optimization.optimizer.category_groups.kan_spline.lr_multiplier"
    )


def test_the_audit_refuses_what_the_build_refuses() -> None:
    """PLANTED: the strict audit fails a KAN arm declaring a legacy ratio in model_kwargs."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.strict_audit import audit_exit_code, audit_report

    doc = _kan_arm()
    doc["model"]["model_kwargs"]["kan_lr_ratio"] = 0.1
    report = audit_report(None, TrainingSettings.settings_from_dict(doc))
    assert audit_exit_code(report, strict=False) == 2
    assert any("kan_lr_ratio" in r.message for r in report.errors), [
        r.message for r in report.errors
    ]
