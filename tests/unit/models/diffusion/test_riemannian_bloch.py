"""The tangent field works in the units of the forward kernel, not in raw M0 and milliseconds."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.strategies.riemannian_bloch_heldout import forward_draw
from spectramr.models.diffusion.riemannian_bloch import RiemannianDiffusionQMap


def test_untrained_output_has_the_scale_of_the_regression_target():
    torch.manual_seed(0)
    model = RiemannianDiffusionQMap(hidden=64)
    # Interior points, so the target is the tangent draw itself.
    theta0 = torch.tensor([[0.8, 1800.0, 250.0]]).repeat(512, 1)
    for t_value in (1e-3, 1e-2):
        t = torch.full((512,), t_value)
        theta_t = forward_draw(model.manifold, theta0, t[:, None], torch.randn_like(theta0))
        target = -model.manifold.log_map(theta_t, theta0) / t[:, None]
        ratio = model(theta_t, t).abs().mean(dim=0) / target.abs().mean(dim=0)
        # A raw-unit head misses M0 and T1 by three orders of magnitude in opposite directions.
        assert (ratio > 1e-3).all() and (ratio < 3).all(), (t_value, ratio)


def test_time_embedding_separates_the_noise_levels():
    model = RiemannianDiffusionQMap(hidden=64)
    seen = []
    model.net.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    theta = torch.tensor([[0.8, 1000.0, 80.0]]).repeat(2, 1)
    model(theta, torch.tensor([0.01, 0.05]))
    assert (seen[0][0, 3:] - seen[0][1, 3:]).norm() > 1.0
