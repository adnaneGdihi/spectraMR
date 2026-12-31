"""Gaussian-diffusion loss and sampler used by FieldColdDiffusionStrategy."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.seeding import generator_from_seed


def _restore(
    restorer: Any,
    x_t: torch.Tensor,
    t_norm: torch.Tensor,
    contrast_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Call the t-conditioned restorer ``R(x_t, t)`` and unwrap its output.

    ``contrast_id`` (when present) is threaded to the restorer so a
    contrast-conditioned ``FieldVelocityUNet`` sees it; contrast-blind restorers
    absorb it via ``**kwargs`` (no-op).
    """
    out = restorer(x_t, field_strength=t_norm, contrast_id=contrast_id)
    if isinstance(out, tuple):
        out = out[0]
    if isinstance(out, dict):
        out = out.get("reconstruction", next(iter(out.values())))
    return out


def _sigma_at(t: int, n_steps: int, sigma_min: float, sigma_max: float) -> float:
    """Gaussian noise std at step ``t``: 0 at t=0, geometric from min (t=1) to max (t=T)."""
    return _sigma_at_time(t / n_steps, n_steps, sigma_min, sigma_max)


def _sigma_at_time(u: float, train_steps: int, sigma_min: float, sigma_max: float) -> float:
    """Noise std the restorer saw in training at conditioning time ``u = t / train_steps``.

    The sampler reads its levels here, so a step count other than ``train_steps`` still
    pairs every noise level with the time it was trained at.
    """
    if u <= 0:
        return 0.0
    if train_steps <= 1:
        return sigma_max
    frac = min((u * train_steps - 1) / (train_steps - 1), 1.0)
    return sigma_min * (sigma_max / sigma_min) ** frac


def gaussian_degrade(
    x: torch.Tensor, t: int, n_steps: int, sigma_min: float, sigma_max: float
) -> torch.Tensor:
    """``D_t(x) = x + sigma_t * eps``, the noising twin of ``field_degrade``."""
    return x + _sigma_at(t, n_steps, sigma_min, sigma_max) * torch.randn_like(x)


@torch.no_grad()
def gaussian_diffusion_sample(
    restorer: Any,
    x_start: torch.Tensor,
    n_steps: int,
    sigma_min: float,
    sigma_max: float,
    seed: int = 0,
    contrast_id: torch.Tensor | None = None,
    train_steps: int | None = None,
) -> torch.Tensor:
    """Bansal Alg. 2 under Gaussian noising, started from the noised ULF image.

    With ``D_s(x0) = x0 + sigma_s * eps_hat`` and ``eps_hat`` read off the current
    iterate, the update ``x - D_t(x0_hat) + D_{t-1}(x0_hat)`` is the deterministic
    DDIM step ``x0_hat + sigma_{t-1} * eps_hat``. The start noise is re-seeded per
    call so every validation pass draws the same noise. ``train_steps`` is the ladder the
    restorer was trained on (default ``n_steps``).
    """
    ladder = n_steps if train_steps is None else train_steps
    gen = generator_from_seed(seed, x_start.device)
    noise = torch.randn(x_start.shape, generator=gen, device=x_start.device, dtype=x_start.dtype)
    x = x_start + _sigma_at_time(1.0, ladder, sigma_min, sigma_max) * noise
    for t in range(n_steps, 0, -1):
        t_norm = torch.full((x.shape[0],), t / n_steps, device=x.device, dtype=x.dtype)
        x0_hat = _restore(restorer, x, t_norm, contrast_id)
        eps_hat = (x - x0_hat) / _sigma_at_time(t / n_steps, ladder, sigma_min, sigma_max)
        x = x0_hat + _sigma_at_time((t - 1) / n_steps, ladder, sigma_min, sigma_max) * eps_hat
    return x
