"""Matching rules of ``param_groups`` that survive the F1 election (SPEC-LIFECYCLE-001 F1).

The 0-user ``freeze`` override was deleted in favour of ``optimization.trainable``; the prefix
matching below is unchanged and was green against the old resolver before the deletion.
"""

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from pydantic import ValidationError  # noqa: E402

from spectramr.config.schemas.optimization import OptimizationConfigSchema  # noqa: E402
from spectramr.infrastructure.training.optimizer_resolution import (  # noqa: E402
    OptimizerConfigurationError,
    resolve_optimizer_spec,
)


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 4)
        self.encoder_aux = nn.Linear(4, 4)
        self.head = nn.Linear(4, 2)


def _resolve(model: nn.Module, **overrides):
    cfg = OptimizationConfigSchema(optimizer={"param_groups": overrides, "learning_rate": 1e-3})
    return resolve_optimizer_spec(cfg, model=model)


def test_dotted_prefix_matches_the_subtree_and_not_a_sibling_sharing_the_string() -> None:
    spec = _resolve(_Net(), encoder={"lr_multiplier": 0.1})
    sizes = {g.name: g.n_params for g in spec.param_groups}
    assert sizes["encoder"] == 2 and sizes["__default__"] == 4


def test_a_key_matching_no_parameter_raises() -> None:
    with pytest.raises(OptimizerConfigurationError, match="matches no parameter"):
        _resolve(_Net(), enc={"lr_multiplier": 0.1})


def test_a_parameter_matching_two_keys_raises() -> None:
    with pytest.raises(OptimizerConfigurationError, match="matches two"):
        _resolve(_Net(), encoder={"lr_multiplier": 0.1}, **{"encoder.weight": {"lr_multiplier": 2}})


def test_the_resolver_writes_no_requires_grad_and_the_freeze_key_is_gone() -> None:
    model = _Net()
    _resolve(model, encoder={"lr_multiplier": 0.1})
    assert all(p.requires_grad for p in model.parameters())
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _resolve(model, encoder={"freeze": True})
