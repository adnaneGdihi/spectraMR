"""Opacity sparsity in TTO is a penalty on sigmoid(logit), not a write into the logit slot."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.optimization.tto import (
    GaussianUpdater,
    OptimizableParameters,
    PhysicsRegularizer,
)
from spectramr.infrastructure.optimization.tto import TestTimeOptimizer as TtoRunner
from spectramr.models.gaussian_splatting.medgs import MedGS


def _reg_loss(lam: float, logits: torch.Tensor) -> torch.Tensor:
    params = OptimizableParameters(means=torch.zeros(logits.shape[0], 3), opacity=logits)
    z = torch.zeros(())
    loss, _ = PhysicsRegularizer(lambda_sparsity=lam).compute_regularization_loss(
        params, params.means, z, z, z
    )
    return loss


def _refine(lam: float, steps: int = 40):
    torch.manual_seed(0)
    cloud = MedGS(num_gaussians=6, volume_shape=(8, 8, 1))
    kspace = torch.randn(1, 1, 8, 8)
    seen: list[torch.Tensor] = []
    update = GaussianUpdater.update

    def spy(gaussians, params):
        seen.append(params.opacity.detach().clone())
        return update(gaussians, params)

    opt = TtoRunner(
        projector=cloud,
        num_steps=steps,
        optimizer_lr=0.05,
        lambda_sparsity=lam,
        device=torch.device("cpu"),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(GaussianUpdater, "update", staticmethod(spy))
        _, history = opt.refine(cloud, kspace)
    return cloud, seen[0], history


def test_penalty_is_weighted_mean_of_activated_opacity() -> None:
    logits = torch.tensor([[-2.0], [0.0], [3.0]])
    expected = 0.3 * torch.sigmoid(logits).mean()
    assert torch.allclose(_reg_loss(0.3, logits), expected)


def test_zero_weight_contributes_exactly_zero() -> None:
    assert _reg_loss(0.0, torch.randn(5, 1)).item() == 0.0


def test_opacity_stays_positive_and_model_holds_what_tto_optimised() -> None:
    cloud, final, history = _refine(lam=0.01)
    assert history[-1] < history[0]
    assert (final > 0).all() and (final < 1).all()
    assert torch.allclose(cloud.get_opacity.detach(), final, atol=1e-6)


def test_higher_weight_gives_lower_mean_opacity() -> None:
    _, low, _ = _refine(lam=0.0)
    _, high, _ = _refine(lam=10.0)
    assert high.mean() < low.mean()


def test_zero_steps_and_zero_weight_leave_the_model_identical() -> None:
    torch.manual_seed(1)
    cloud = MedGS(num_gaussians=5, volume_shape=(8, 8, 1))
    with torch.no_grad():
        cloud._scale.add_(torch.randn_like(cloud._scale))
        cloud._opacity.add_(torch.randn_like(cloud._opacity))
    before = {k: v.detach().clone() for k, v in cloud.named_parameters()}
    TtoRunner(projector=cloud, num_steps=0, lambda_sparsity=0.0, device=torch.device("cpu")).refine(
        cloud, torch.randn(1, 1, 8, 8)
    )
    for k, v in cloud.named_parameters():
        assert torch.allclose(v, before[k], atol=1e-6), k


def test_the_sparsity_default_has_one_owner() -> None:
    import inspect

    from spectramr.infrastructure.optimization.tto.physics_regularizer import (
        DEFAULT_LAMBDA_SPARSITY,
    )

    for cls in (PhysicsRegularizer, TtoRunner):
        default = inspect.signature(cls.__init__).parameters["lambda_sparsity"].default
        assert default == DEFAULT_LAMBDA_SPARSITY == 0.01
