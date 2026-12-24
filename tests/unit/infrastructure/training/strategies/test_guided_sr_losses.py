"""``training.guided_sr`` reaches the criteria GuidedSuperResolutionStrategy builds."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from spectramr.config.schemas.training.guided_sr import GuidedSRConfigSchema
from spectramr.infrastructure.training.strategies.guided_sr_losses import (
    build_guided_sr_criteria,
    used_criteria_kwargs,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.models.losses.hfen_loss import HFENLoss
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.ssim_loss import SSIMLoss

CPU = torch.device("cpu")


def _hyper(module: torch.nn.Module) -> dict:
    return {k: v for k, v in vars(module).items() if not k.startswith("_")}


def _build(**block):
    return build_guided_sr_criteria(GuidedSRConfigSchema(**block), CPU)


def test_default_build_equals_the_old_constructor_state() -> None:
    new = _build()
    old = {
        "bce": create_loss("bce_with_logits"),
        "ref": create_loss("l2"),
        "content": create_loss("l1"),
        "ssim": SSIMLoss(window_size=7),
        "hfen": HFENLoss(),
    }
    for name, module in old.items():
        built = getattr(new, name)
        assert type(built) is type(module), name
        assert _hyper(built) == _hyper(module), name
        torch.testing.assert_close(built.state_dict(), module.state_dict())


def _img(seed: int) -> torch.Tensor:
    return torch.rand(2, 1, 32, 32, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize(
    ("term", "block"),
    [
        ("ssim", {"ssim": {"window_size": 3}}),
        ("ssim", {"ssim": {"sigma": 0.5}}),
        ("ssim", {"ssim": {"data_range": 4.0, "auto_range": False}}),
        ("ssim", {"ssim": {"k1": 0.2}}),
        ("ssim", {"ssim": {"k2": 0.3}}),
        ("ssim", {"ssim": {"reduction": "sum"}}),
        ("hfen", {"hfen": {"kernel_size": 5}}),
        ("hfen", {"hfen": {"sigma": 0.7}}),
        ("hfen", {"hfen": {"normalize": False}}),
        ("hfen", {"hfen": {"reduction": "sum"}}),
        ("ref", {"ref_consistency_reduction": "sum"}),
        ("content", {"content_reduction": "sum"}),
    ],
    ids=lambda v: str(v) if not isinstance(v, str) else v,
)
def test_a_field_changes_the_computed_term(term: str, block: dict) -> None:
    pred, target = _img(0), _img(1)
    default, changed = getattr(_build(), term), getattr(_build(**block), term)
    assert not torch.isclose(default(pred, target), changed(pred, target))


@pytest.mark.parametrize("block", [{"adv_reduction": "sum"}, {"adv_pos_weight": 3.0}])
def test_a_bce_field_changes_the_adversarial_term(block: dict) -> None:
    logits = torch.randn(4, 1, 8, 8, generator=torch.Generator().manual_seed(0))
    ones = torch.ones_like(logits)
    assert not torch.isclose(_build().bce(logits, ones), _build(**block).bce(logits, ones))


def test_bce_weight_scales_the_term() -> None:
    logits = torch.randn(4, 1, 8, 8, generator=torch.Generator().manual_seed(0))
    zeros = torch.zeros_like(logits)
    torch.testing.assert_close(
        _build(adv_weight=2.0).bce(logits, zeros), 2.0 * _build().bce(logits, zeros)
    )


def test_the_stamp_reads_the_values_the_modules_use() -> None:
    stamp = used_criteria_kwargs(
        _build(
            adv_pos_weight=3.0,
            content_reduction="sum",
            ssim={"window_size": 9, "k1": 0.2},
            hfen={"kernel_size": 7},
        )
    )
    assert stamp["bce_with_logits"] == {"reduction": "mean", "weight": None, "pos_weight": 3.0}
    assert stamp["l1_content"] == {"reduction": "sum"}
    assert (stamp["ssim"]["window_size"], stamp["ssim"]["K1"]) == (9, 0.2)
    assert stamp["hfen"]["kernel_size"] == 7


def test_the_strategy_builds_and_stamps_the_declared_criteria() -> None:
    path = TrainingStrategyFactory.STRATEGY_CLASS_PATHS["guided_sr"]
    module, name = path.rsplit(".", 1)
    cls = getattr(__import__(module, fromlist=[name]), name)
    env = MagicMock()
    env.device = CPU
    env.config.optimization.precision.dtype = "float32"
    env.config.optimization.gradient.clip.enabled = False
    env.config.optimization.gradient.clip.method = "norm"
    env.config.optimization.gradient.clip.value = 1.0
    env.config.optimization.gradient.activation_offload = "none"
    env.config.parallel = None
    env.config.training.guided_sr = GuidedSRConfigSchema(
        ssim={"window_size": 9}, adv_pos_weight=2.0
    )
    with (
        patch("spectramr.infrastructure.di.di_container.resolve_service") as resolve,
        patch(f"{module}.UnifiedReconstructionLossComputer"),
    ):
        resolve.return_value = MagicMock()
        strat = cls(env=env)
    assert strat._ssim_loss.window_size == 9
    assert float(strat._bce_loss.pos_weight) == 2.0
    stamped = strat._snapshot_context()["guided_sr"]
    assert stamped["ssim"]["window_size"] == 9 and stamped["bce_with_logits"]["pos_weight"] == 2.0
