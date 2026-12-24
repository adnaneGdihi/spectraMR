"""Every term of a disentangled arm trains once, at the weight the shared table resolves.

The computer had a private resolver: it read ``losses.reconstruction``/``latent``
``lambda_*`` fields (schema defaults included) and never saw ``losses.image_losses``, so a
declared ``ssim weight: 0.5`` trained at 0.0 and an unknown name trained at 1.0. The
reconstruction term was also stacked under three keys (``recon_a``, ``<loss_type>``,
``recon``), so a declared ``lambda_recon`` counted twice on it, and its own
``_stack_components`` skipped the base guards (zero objective, ``loss_schedule``).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses.computers.unified_disentangled import (
    UnifiedDisentangledLossComputer,
)
from tests.fixtures.run_losses import director_losses

PAST_WARMUP = 2000  # l1 is warm-up gated for the default 1000 iterations


def _settings(image_losses: list[dict], **losses):
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.settings_from_dict(
        {
            "model": {"model_type": "unet"},
            "data": {"dataset_type": "synthetic"},
            "optimization": {},
            "logging": {},
            "losses": {"policy": {"output_domain": "image"}, "image_losses": image_losses, **losses},
        }
    )


def _computer(image_losses: list[dict], **losses) -> UnifiedDisentangledLossComputer:
    settings = _settings(image_losses, **losses)
    return UnifiedDisentangledLossComputer(settings, losses=director_losses(settings))


def _batch() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        k: torch.rand(2, 1, 16, 16, generator=g) for k in ("pred", "x_ab", "x_b", "x_ba", "x_a")
    }


def test_each_declared_term_trains_once_at_its_declared_weight() -> None:
    """l1 1.0 + ssim 0.5 + lambda_recon 2: was {recon_a: 2, l1: 1, recon: 2, ssim: 0}."""
    comp = _computer(
        [{"name": "l1", "weight": 1.0}, {"name": "ssim", "weight": 0.5}],
        reconstruction={"loss_type": "l1", "lambda_recon": 2.0},
    )
    b = _batch()
    target = torch.rand(2, 1, 16, 16, generator=torch.Generator().manual_seed(1))
    out = comp.compute(
        b["pred"],
        target,
        iteration=PAST_WARMUP,
        is_paired=True,
        x_ab=b["x_ab"],
        x_b=b["x_b"],
        x_ba=b["x_ba"],
        x_a=b["x_a"],
    )

    expected = (
        F.l1_loss(b["pred"], target)
        + 2.0 * (F.l1_loss(b["x_ab"], b["x_b"]) + F.l1_loss(b["x_ba"], b["x_a"]))
        + 0.5 * comp.losses["ssim"](b["pred"], target)
    )
    torch.testing.assert_close(out.total, expected)
    # The historical keys are logged, not summed.
    assert out.components["recon"] is out.components["l1"] is out.components["recon_a"]


def test_a_declared_mse_weight_is_the_weight_applied() -> None:
    comp = _computer([{"name": "l2", "weight": 5.0}], reconstruction={"loss_type": "l2"})
    assert comp._get_loss_weight("l2", iteration=0) == 5.0


def test_a_second_declared_image_loss_trains_at_its_list_weight() -> None:
    comp = _computer(
        [{"name": "l2", "weight": 1.0}, {"name": "ssim", "weight": 7.0}],
        reconstruction={"loss_type": "l2"},
    )
    assert comp._get_loss_weight("ssim", iteration=0) == 7.0  # the private resolver returned 0.0


def test_an_unknown_name_raises_instead_of_training_at_one() -> None:
    comp = _computer([{"name": "l2", "weight": 1.0}], reconstruction={"loss_type": "l2"})
    with pytest.raises(ConfigurationError, match="declared nowhere"):
        comp._get_loss_weight("not_a_declared_loss", iteration=0)


def test_the_curriculum_shapes_the_declared_weight_not_lambda_recon() -> None:
    """lambda_recon unwritten (0.0) used to zero the declared l1 for the whole warm-up."""
    comp = _computer(
        [{"name": "l1", "weight": 3.0}],
        reconstruction={
            "loss_type": "l1",
            "use_curriculum_scheduling": True,
            "curriculum_warmup_epochs": 2.0,
            "curriculum_max_epochs": 4.0,
            "curriculum_l1_end_weight": 1.0,
        },
    )

    def weight(epoch: int) -> float:
        return comp._get_loss_weight("l1", epoch, iteration=PAST_WARMUP)

    assert weight(0) == pytest.approx(3.0)
    assert weight(3) == pytest.approx(2.0)
    assert weight(4) == pytest.approx(1.0)
    assert weight(50) == pytest.approx(1.0)  # held at the end weight, no jump back
    assert comp._get_loss_weight("l1", 0, iteration=0) == 0.0  # the warm-up gate still applies


def test_a_loss_schedule_override_reaches_the_stack() -> None:
    comp = _computer([{"name": "l2", "weight": 1.0}], reconstruction={"loss_type": "l2"})
    pred, target = torch.rand(2, 1, 8, 8), torch.rand(2, 1, 8, 8)
    comp.scheduled_weights = {"l2": 0.25}
    out = comp.compute(pred, target, iteration=PAST_WARMUP)
    torch.testing.assert_close(out.total, 0.25 * F.mse_loss(pred, target))


def test_a_zero_objective_after_warmup_raises() -> None:
    """The base stack's guard: the override returned a zero total and trained nothing."""
    comp = _computer([{"name": "l2", "weight": 1.0}], reconstruction={"loss_type": "l2"})
    comp.scheduled_weights = {"l2": 0.0}
    pred = torch.rand(2, 1, 8, 8, requires_grad=True)
    with pytest.raises(ConfigurationError, match="Loss objective is zero"):
        comp.compute(pred, torch.rand(2, 1, 8, 8), iteration=PAST_WARMUP)


def test_a_kspace_loss_it_cannot_score_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="image-domain terms only"):
        _computer(
            [{"name": "l2", "weight": 1.0}],
            reconstruction={"loss_type": "l2"},
            kspace_losses=[{"name": "weighted_kspace_l1", "weight": 0.5}],
        )
