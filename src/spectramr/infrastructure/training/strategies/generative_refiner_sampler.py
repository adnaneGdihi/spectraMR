"""Sampling loop of the generative refiner, moved out of the class file."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

ForwardOp = Callable[[torch.Tensor, dict[str, Any]], torch.Tensor]


def refiner_sample(
    model: Any,
    y: torch.Tensor,
    b_t: torch.Tensor,
    *,
    alphas_cumprod: torch.Tensor,
    forward_op: ForwardOp,
    op_kwargs: dict[str, Any] | None = None,
    n_steps: int = 50,
    guidance_weight: float = 1.0,
    contrast_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalized DDIM/DPS reverse sampling with a pluggable forward operator.

    ``contrast_id`` (optional, per-sample ``[B]``) conditions the widened score net's
    FiLM (only when the net's ``use_contrast_conditioning`` is on).

    Generalizes :func:`ulf_dps_sample`: the only arm-specific piece is ``forward_op``,
    which maps the current clean-image estimate ``x0_hat`` to its predicted measurement
    ``A(x0_hat)`` compared against ``y``. Each step predicts ``eps`` -> ``x0_hat``
    (clamped to the data range), takes the deterministic DDIM (eta=0) prior step, then
    subtracts the residual-normalized guidance ``(zeta / ||r||) * grad`` (Chung et al.
    2023, Alg-1). ``guidance_weight = 0`` (zeta) => plain prior sampling (the ablation).
    Guidance forces autograd through the score net even under an outer ``no_grad``; the
    unguided chain builds no graph and never evaluates ``forward_op``.
    """
    op_kwargs = op_kwargs or {}
    timesteps = alphas_cumprod.shape[0]
    n = max(1, min(int(n_steps), timesteps))
    idx = torch.linspace(timesteps - 1, 0, n, device=y.device).round().long().tolist()
    b_t_vec = b_t.reshape(-1).to(y.device)
    zeta = float(guidance_weight)
    x = torch.randn_like(y)
    with torch.set_grad_enabled(zeta > 0.0):
        for i in range(n):
            t = idx[i]
            x = x.detach().requires_grad_(zeta > 0.0)
            t_b = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
            eps = model(x, timesteps=t_b, field_strength=b_t_vec, contrast_id=contrast_id)
            a_t = alphas_cumprod[t]
            x0_hat = (x - (1.0 - a_t).sqrt() * eps) / a_t.sqrt().clamp_min(1e-3)
            x0_hat = x0_hat.clamp(-1.0, 2.0)  # data range guard (images are [0,1])
            if i < n - 1:
                a_next = alphas_cumprod[idx[i + 1]]
                x_prior = a_next.sqrt() * x0_hat + (1.0 - a_next).sqrt() * eps
            else:
                x_prior = x0_hat
            if zeta > 0.0:
                residual = forward_op(x0_hat, {**op_kwargs, "contrast_id": contrast_id}) - y
                grad = torch.autograd.grad(residual.pow(2).sum(), x)[0]
                rnorm = (
                    residual.detach()
                    .pow(2)
                    .flatten(1)
                    .sum(1)
                    .sqrt()
                    .clamp_min(1e-8)
                    .view(-1, 1, 1, 1)
                )
                x = (x_prior.detach() - (zeta / rnorm) * grad).detach()
            else:
                x = x_prior.detach()
    return x.detach().clamp(0.0, 1.0)
