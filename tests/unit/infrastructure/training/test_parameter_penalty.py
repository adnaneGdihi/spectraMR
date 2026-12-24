"""``ParameterPenaltyHook`` (SPEC-LIFECYCLE-001 F5): the closure reports it detached."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema
from spectramr.config.schemas.training.fine_tune import AnchorSchema, FineTuneSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.checkpointing.restore import CheckpointPartMissingError
from spectramr.infrastructure.training.parameter_penalty import LOG_KEY, ParameterPenaltyHook
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from tests.unit.infrastructure.training._anchor_support import write_parent


def test_the_log_key_is_anchored_l2() -> None:
    assert LOG_KEY == "anchored_l2"


def test_the_anchor_is_mounted_at_training_fine_tune_not_at_the_top_level() -> None:
    from spectramr.config.settings import TrainingSettings

    # Rewritten on purpose (F5): the block now lives under ``training``, still never top-level.
    assert "fine_tune" in TrainingStrategyConfigSchema.model_fields
    assert "fine_tune" not in TrainingSettings.model_fields


def test_an_anchor_needs_an_explicit_positive_weight_and_a_known_importance() -> None:
    with pytest.raises(ValueError):
        AnchorSchema(importance="uniform")
    with pytest.raises(ValueError):
        AnchorSchema(importance="uniform", weight=0.0)
    with pytest.raises(ValueError):
        AnchorSchema(importance="ewc", weight=1.0)


def test_apply_adds_the_penalty_and_logs_it_detached() -> None:
    model = nn.Linear(2, 1)
    hook = ParameterPenaltyHook.from_config(
        model, AnchorSchema(importance="uniform", weight=1.0), parent_path=None
    )
    with torch.no_grad():
        model.weight.add_(1.0)
    total, logged = hook.apply(torch.zeros(()))
    assert total.requires_grad
    assert not logged[LOG_KEY].requires_grad
    assert logged[LOG_KEY].item() > 0


def test_fisher_importance_weights_each_parameter_by_the_parents_diagonal(tmp_path) -> None:
    model = nn.Linear(2, 1, bias=False)
    parent = write_parent(tmp_path, model, fisher=3.0)
    hook = ParameterPenaltyHook.from_config(
        model, AnchorSchema(importance="fisher", weight=2.0), parent_path=parent
    )
    with torch.no_grad():
        model.weight.add_(1.0)
    _, logged = hook.apply(torch.zeros(()))
    assert logged[LOG_KEY].item() == pytest.approx(0.5 * 2.0 * 3.0 * 2)  # (w/2) * F * sum d^2


def test_fisher_importance_names_the_missing_operation_and_the_file(tmp_path) -> None:
    model = nn.Linear(2, 1)
    parent = write_parent(tmp_path, model)
    with pytest.raises(CheckpointPartMissingError, match=r"step_00000010.*fisher_diagonal"):
        ParameterPenaltyHook.from_config(
            model, AnchorSchema(importance="fisher", weight=1.0), parent_path=parent
        )


def test_fisher_importance_without_a_parent_raises() -> None:
    with pytest.raises(ConfigurationError, match="fisher_diagonal"):
        ParameterPenaltyHook.from_config(
            nn.Linear(2, 1), AnchorSchema(importance="fisher", weight=1.0), parent_path=None
        )


class _Strategy(BaseTrainingStrategy):
    def _compute_losses_impl(self, *args, **kwargs):  # pragma: no cover - stub
        return {}


class _OwnsItsClosure(_Strategy):
    def train_step(self, *args, **kwargs):  # pragma: no cover - stub
        return []


def _bare(cls, tmp_path, *, anchor=True, parent=True, importance="uniform"):
    model = nn.Linear(2, 1)
    path = write_parent(tmp_path, model) if parent else None
    fine_tune = FineTuneSchema(anchor=AnchorSchema(importance=importance, weight=1.0) if anchor else None)
    strategy = object.__new__(cls)
    strategy.config = SimpleNamespace(
        training=SimpleNamespace(fine_tune=fine_tune), model=SimpleNamespace(checkpoint_path=path)
    )
    strategy.env = SimpleNamespace(generator=model, discriminator=None, opt_g=None)
    return strategy


def test_no_anchor_builds_no_hook(tmp_path) -> None:
    assert ParameterPenaltyHook.for_strategy(_bare(_Strategy, tmp_path, anchor=False)) is None


def test_an_anchor_without_a_parent_checkpoint_raises(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match=r"model\.checkpoint_path"):
        ParameterPenaltyHook.for_strategy(_bare(_Strategy, tmp_path, parent=False))


def test_a_strategy_with_its_own_train_step_refuses_the_anchor(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="_OwnsItsClosure"):
        ParameterPenaltyHook.for_strategy(_bare(_OwnsItsClosure, tmp_path))


def _fine_tune(strategy, steps: int, lr: float = 0.1) -> tuple[nn.Module, dict]:
    """Run ``steps`` SGD steps through the base ``train_step`` closure on a regression toy."""
    model = strategy.generator_model
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    x, y = torch.randn(8, 2), torch.randn(8, 1)
    strategy.prepares_model_input = False
    strategy.adapter_chains = {}
    strategy._compute_losses = lambda inp, tgt, epoch, **_: (
        {"g_total_loss": nn.functional.mse_loss(model(inp), tgt)}, {}
    )
    strategy._handle_anomalies = lambda losses, metrics, epoch: losses
    for _ in range(steps):
        (step,) = strategy.train_step(None, 0, input_batch=x, target_batch=y)
        opt.zero_grad()
        step["closure"]().backward()
        opt.step()
    return model, strategy._last_step_metrics


def _run(tmp_path, anchor: bool):
    torch.manual_seed(0)
    strategy = _bare(_Strategy, tmp_path / str(anchor), anchor=anchor)
    parent = strategy.generator_model.weight.detach().clone()
    strategy._parameter_penalty = ParameterPenaltyHook.for_strategy(strategy)
    torch.manual_seed(1)
    model, metrics = _fine_tune(strategy, steps=20)
    return (model.weight.detach() - parent).norm().item(), metrics


def test_the_base_closure_logs_the_penalty_and_keeps_weights_nearer_the_parent(tmp_path) -> None:
    free_drift, free_metrics = _run(tmp_path, anchor=False)
    anchored_drift, metrics = _run(tmp_path, anchor=True)
    assert LOG_KEY not in free_metrics
    assert metrics[LOG_KEY] > 0
    assert anchored_drift < free_drift


def _two_layer() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))


def _drift(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)


def test_a_parameter_the_parent_lacks_is_excluded_and_stamped(tmp_path) -> None:
    model = _two_layer()
    parent = write_parent(tmp_path, nn.Sequential(nn.Linear(2, 2)))
    hook = ParameterPenaltyHook.from_config(
        model, AnchorSchema(importance="uniform", weight=2.0), parent_path=parent
    )
    assert set(hook.penalty.anchor) == {"0.weight", "0.bias"}
    assert hook.provenance["n_anchored"] == 2
    assert hook.provenance["n_missing"] == 2
    assert hook.provenance["missing"] == ["1.weight", "1.bias"]
    assert hook.provenance["n_shape_mismatch"] == 0
    _drift(model)
    _, logged = hook.apply(torch.zeros(()))
    manual = 0.5 * 2.0 * sum(float((p.detach() - hook.penalty.anchor[n]).pow(2).sum())
                             for n, p in model.named_parameters() if n.startswith("0."))
    assert logged[LOG_KEY].item() == pytest.approx(manual)
    assert manual == pytest.approx(0.5 * 2.0 * 6)  # 4 weights + 2 biases, each moved by 1


def test_a_shape_mismatched_parameter_is_excluded_and_stamped(tmp_path) -> None:
    model = _two_layer()
    other = nn.Sequential(nn.Linear(2, 2), nn.Linear(3, 1))
    hook = ParameterPenaltyHook.from_config(
        model, AnchorSchema(importance="uniform", weight=1.0), parent_path=write_parent(tmp_path, other)
    )
    assert "1.weight" not in hook.penalty.anchor
    assert hook.provenance["shape_mismatch"] == ["1.weight"]
    assert hook.provenance["n_shape_mismatch"] == 1
    assert hook.provenance["n_anchored"] == 3


def test_require_all_refuses_a_parent_that_lacks_a_parameter(tmp_path) -> None:
    parent = write_parent(tmp_path, nn.Sequential(nn.Linear(2, 2)))
    with pytest.raises(ConfigurationError, match="require_all"):
        ParameterPenaltyHook.from_config(
            _two_layer(),
            AnchorSchema(importance="uniform", weight=1.0, require_all=True),
            parent_path=parent,
        )


def test_nothing_matching_the_parent_raises(tmp_path) -> None:
    parent = write_parent(tmp_path, nn.Sequential(nn.Linear(5, 5)))
    with pytest.raises(ConfigurationError, match="nothing to anchor"):
        ParameterPenaltyHook.from_config(
            _two_layer(), AnchorSchema(importance="uniform", weight=1.0), parent_path=parent
        )


def test_a_fisher_lacking_an_anchored_parameter_raises() -> None:
    from spectramr.models.losses.registry import create_loss

    model = _two_layer()
    penalty = create_loss("anchored_l2", importance="fisher", weight=1.0)
    fisher = {n: torch.ones_like(p) for n, p in model.named_parameters() if n != "0.bias"}
    with pytest.raises(ValueError, match=r"0\.bias"):
        penalty.bind(model, fisher, ["0.weight", "0.bias"])
    penalty.bind(model, fisher, ["0.weight"])  # an excluded parameter needs no Fisher entry
    assert set(penalty.anchor) == {"0.weight"}
