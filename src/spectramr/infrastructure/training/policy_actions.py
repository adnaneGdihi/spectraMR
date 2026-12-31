"""An action that is a discrete choice and, for some choices, continuous settings.

The policy draws ``u ~ N(mean, std)`` of the chosen family; the environment plays ``sigmoid(u)``
as fractions of the feasible box. The log probability is that of ``u``: the map from ``u`` to the
scan is the environment's, a function of the state alone, so it cancels in score-function and
likelihood-ratio gradients.
"""

from __future__ import annotations

import math

import torch

__all__ = ["draw_settings", "sample_discrete", "settings_log_prob"]


def sample_discrete(log_p: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """One action per row of ``log_p`` (Gumbel maximum), drawn on the host's ``generator``."""
    uniform = torch.rand(log_p.shape, generator=generator).to(log_p.device)
    return (log_p - (-uniform.clamp_min(1e-20).log()).log()).argmax(1)


def _moments(
    params: torch.Tensor, actions: torch.Tensor, init_std: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``params [B, F, 2, D]``: mean and log std of the chosen family, and whether it has one."""
    families = params.shape[1]
    chosen = params[torch.arange(len(actions)), actions.clamp_max(families - 1)]
    log_std = (chosen[:, 1] + math.log(init_std)).clamp(-4.0, 1.0)
    return chosen[:, 0], log_std, actions < families


def draw_settings(
    params: torch.Tensor,
    actions: torch.Tensor,
    init_std: float,
    generator: torch.Generator,
    *,
    sample: bool,
) -> torch.Tensor:
    """``u [B, D]``: a draw of the chosen family's settings, or its mean."""
    mean, log_std, _ = _moments(params, actions, init_std)
    if not sample:
        return mean
    noise = torch.randn(mean.shape, generator=generator).to(mean.device)
    return mean + log_std.exp() * noise


def settings_log_prob(
    params: torch.Tensor,
    actions: torch.Tensor,
    u: torch.Tensor,
    used: torch.Tensor,
    probs: torch.Tensor,
    init_std: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``log p(u)`` of the settings an action plays, and the entropy expected over ``probs``.

    ``used [F, D]`` marks the settings each family has; the others move nothing and count for
    nothing. An action without settings (stop, a scanner) adds no term.
    """
    mean, log_std, scans = _moments(params, actions, init_std)
    families = params.shape[1]
    mine = used[actions.clamp_max(families - 1)] * scans[:, None]
    z = (u - mean) * (-log_std).exp()
    log_p = ((-0.5 * z.square() - log_std - 0.5 * math.log(2 * math.pi)) * mine).sum(1)
    every = (params[:, :, 1] + math.log(init_std)).clamp(-4.0, 1.0)
    entropy = ((every + 0.5 * math.log(2 * math.pi * math.e)) * used).sum(-1)
    return log_p, (entropy * probs[:, :families]).sum(1)
