"""Which scan a patient gets next, from the mapping network's uncertainty, under a time budget.

A candidate is one contrast of the session, that is a sequence at a voxel size. Its value is the
information it would add to the maps' log variances, were the estimate Gaussian and the voxels
independent: with prior variances ``P`` (the network's), signal Jacobian ``J``, image noise ``s``
and ``f`` the share of the target k-space the scan samples,

    ``P' = P - f (P J)^2 / (s^2 + f J^T P J)``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from spectramr.infrastructure.physics.signal_models.spin_echo_maps import spin_echo_log_jacobian

__all__ = [
    "PROTOCOL_POLICIES",
    "information_gain",
    "posterior_variance",
    "register_protocol_policy",
    "run_policy",
]

#: ``(score [B, N], affordable [B, N], order, generator) -> chosen contrast [B]``.
Policy = Callable[..., torch.Tensor]
PROTOCOL_POLICIES: dict[str, Policy] = {}


def register_protocol_policy(name: str) -> Callable[[Policy], Policy]:
    def add(policy: Policy) -> Policy:
        if PROTOCOL_POLICIES.setdefault(name, policy) is not policy:
            raise ValueError(f"protocol policy {name!r} is registered twice")
        return policy

    return add


def posterior_variance(
    var: torch.Tensor, jacobian: torch.Tensor, noise: torch.Tensor, fraction: torch.Tensor
) -> torch.Tensor:
    """``var`` and ``jacobian`` ``[B, N, P, H, W]`` (``var`` may broadcast over ``N``), ``noise`` and
    ``fraction`` ``[B, N]``: the variances after each candidate alone, ``[B, N, P, H, W]``."""
    noise, fraction = noise[:, :, None, None, None], fraction[:, :, None, None, None]
    cross = var * jacobian
    total = noise.square() + fraction * (jacobian * cross).sum(2, keepdim=True)
    return var - fraction * cross.square() / total.clamp_min(1e-20)


def information_gain(
    var: torch.Tensor,
    jacobian: torch.Tensor,
    noise: torch.Tensor,
    fraction: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """``[B, N]``: ``sum log(P / P')`` over the maps and the voxels of ``mask`` ``[B, 1, H, W]``."""
    after = posterior_variance(var[:, None], jacobian, noise, fraction)
    gain = (var[:, None].clamp_min(1e-12) / after.clamp_min(1e-12)).log()
    return (gain * mask[:, None]).sum((2, 3, 4))


def scan_information(
    estimate: torch.Tensor,
    var: torch.Tensor,
    protocols: list,
    noise: torch.Tensor,
    width: torch.Tensor,
    fraction: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """:func:`information_gain` of spin-echo candidates. ``noise`` ``[B, N]`` is per k-space sample
    at each candidate's own matrix and ``width`` its share ``m / n`` of the targets' matrix: the
    samples are scaled by ``n / m`` on the target grid, their noise with them. ``fraction`` is the
    share of the target grid's k-space acquired."""
    jacobian = spin_echo_log_jacobian(estimate, protocols)
    return information_gain(var, jacobian, noise / width.clamp_min(1e-3), fraction, mask)


@register_protocol_policy("greedy")
def greedy(score: torch.Tensor, affordable: torch.Tensor, **_: object) -> torch.Tensor:
    """The most information per second."""
    return score.masked_fill(~affordable, -torch.inf).argmax(1)


@register_protocol_policy("fixed")
def fixed(
    score: torch.Tensor, affordable: torch.Tensor, *, order: torch.Tensor, **_: object
) -> torch.Tensor:
    """The first affordable contrast of ``order``."""
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.numel(), device=order.device)
    return rank.expand_as(score).masked_fill(~affordable, order.numel()).argmin(1)


@register_protocol_policy("random")
def random(
    score: torch.Tensor, affordable: torch.Tensor, *, generator: torch.Generator, **_: object
) -> torch.Tensor:
    """An affordable contrast, uniformly."""
    draw = torch.rand(score.shape, generator=generator).to(score.device)
    return draw.masked_fill(~affordable, -1.0).argmax(1)


def run_policy(
    name: str,
    *,
    estimate: Callable[[torch.Tensor], torch.Tensor],
    value: Callable[..., torch.Tensor],
    cost: torch.Tensor,
    budget: float,
    order: torch.Tensor,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, object]:
    """Acquire one contrast at a time until none is affordable.

    Every policy starts with ``order[0]``, a localiser: the network is not trained on an empty
    session. ``estimate(present [B, N])`` returns the network's output, ``value(output)`` the
    ``[B, N]`` information of each candidate, ``cost`` ``[B, N]`` is in seconds.
    Returns ``(present, seconds used [B], last output)``.
    """
    if name not in PROTOCOL_POLICIES:
        raise ValueError(f"unknown protocol policy {name!r}; known {sorted(PROTOCOL_POLICIES)}")
    present = torch.zeros_like(cost)
    present[:, order[0]] = 1.0
    used = cost[:, order[0]].clone()
    if bool((used > budget).any()):
        raise ValueError(f"scan_policy.budget_s={budget} does not cover the first scan")
    output = estimate(present)
    for _ in range(cost.shape[1] - 1):
        affordable = (present == 0) & (used[:, None] + cost <= budget + 1e-6)
        # Validation only: one host read per step ends the pass once no patient can scan more.
        if not bool(affordable.any()):
            break
        score = value(output) / cost.clamp_min(1e-6)
        choice = PROTOCOL_POLICIES[name](score, affordable, order=order, generator=generator)
        take = torch.zeros_like(present).scatter_(1, choice[:, None], 1.0) * affordable
        present = present + take
        used = used + (take * cost).sum(1)
        output = estimate(present)
    return present, used, output
