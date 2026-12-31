"""Pick the degradations that give a volume the measured quality of a target (a contextual bandit).

The action is one chain: which axes are on and their strengths, in the configured order. The
reward is the share of the descriptor gap closed, less a cost per axis; no pixel of the target enters.
``QualityMatchingStrategy`` hands its steps here when ``training.degradation_policy`` is set.
"""

from __future__ import annotations

import logging
import math
from typing import Any, cast

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.core.seed_lookup import fixed_seed
from spectramr.infrastructure.physics.quality_env import QualityEnv, range_records
from spectramr.infrastructure.training.policy_gradient import actor_critic_loss
from spectramr.models.losses.elementary import shared_loss

logger = logging.getLogger(__name__)

__all__ = ["PolicyObjective", "policy_gradient_loss", "regression_loss"]


def policy_gradient_loss(
    net: Any, env: QualityEnv, volumes: list[torch.Tensor], source: torch.Tensor,
    target: torch.Tensor, *, samples: int, step_cost: float, entropy: float,
) -> dict[str, torch.Tensor]:  # fmt: skip
    """REINFORCE with a learned baseline on ``samples`` chains per volume."""
    heads = net.heads(net(env.state(source, target)))
    on = heads.on.sample((samples,))
    theta = heads.strength.sample((samples,)).clamp(1e-4, 1.0 - 1e-4)
    on_list, theta_list = on.tolist(), theta.tolist()
    achieved = torch.stack([
        torch.stack([
            env.describe(env.apply(v, on_list[s][i], theta_list[s][i]))
            for i, v in enumerate(volumes)
        ])
        for s in range(samples)
    ])  # fmt: skip
    reward = env.gap_closed(achieved, source, target) - step_cost * on.sum(-1)
    log_p = heads.on.log_prob(on).sum(-1) + (heads.strength.log_prob(theta) * on).sum(-1)
    advantage = reward - heads.value.detach()
    bonus = shared_loss("gated_entropy_bonus")(
        heads.on.entropy(), heads.strength.entropy(), heads.on.probs
    )
    loss = actor_critic_loss(advantage * log_p, heads.value.expand_as(reward), reward)
    return {"loss_total": loss - entropy * bonus}


def regression_loss(
    net: Any, env: QualityEnv, source: torch.Tensor, target: torch.Tensor,
    true_on: torch.Tensor, true_theta: torch.Tensor,
) -> dict[str, torch.Tensor]:  # fmt: skip
    """Cross-entropy on which axes made the target, squared error on the strengths of those."""
    heads = net.heads(net(env.state(source, target)))
    on = shared_loss("bce_with_logits")(heads.on.logits, true_on)
    strength = shared_loss("weighted_residual_mean")(
        (heads.strength.mean - true_theta).square(), true_on
    )
    return {"loss_total": on + 4.0 * strength}


class PolicyObjective:
    """Trains the ``degradation_policy`` network; validation applies its chain to the input."""

    def __init__(self, cfg: Any, generator: Any) -> None:
        net = unwrap_model(generator)
        declared = (getattr(net, "axes", None), getattr(net, "attributes", None))
        if declared != (list(cfg.axes), list(cfg.attributes)):
            raise ValueError(
                f"model.model_kwargs axes, attributes are {declared}; training.degradation_policy "
                f"has {list(cfg.axes)}, {list(cfg.attributes)}"
            )
        net.method, net.intensity_percentile = cfg.method, float(cfg.intensity_percentile)
        ranges = range_records(cfg.severity_axes)
        if net.severity_axes not in ({}, ranges):
            raise ValueError(
                f"model.model_kwargs.severity_axes is {net.severity_axes}; "
                f"training.degradation_policy.severity_axes is {ranges}"
            )
        net.severity_axes = ranges
        self._cfg, self._generator = cfg, generator
        self._quality = QualityEnv(
            cfg.axes,
            cfg.attributes,
            percentile=cfg.intensity_percentile,
            seed=fixed_seed("quality_matching_fit"),
            severity_axes=cfg.severity_axes,
        )
        self.target_batch: torch.Tensor | None = None
        self.scores: dict[str, float] = {}
        logger.info("degradation policy: %s", cfg.model_dump(mode="json"))
        for name, local in self._quality.ranges.items():
            logger.info("degradation policy: range of %s: %s", name, local.provenance())

    def _state_of(
        self, inputs: torch.Tensor, targets: torch.Tensor
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepared volumes, their descriptors, the wanted ones, and the true chain if simulated."""
        env = self._quality
        volumes = [env.prepare(x) for x in inputs]
        source = torch.stack([env.describe(v) for v in volumes])
        size = (len(volumes), len(env.axes))
        true_on = (torch.rand(size, device=inputs.device) < 0.5).float()
        true_theta = torch.rand(size, device=inputs.device)
        if self._cfg.target == "simulated":
            made = [
                env.apply(v, o, t)
                for v, o, t in zip(volumes, true_on.tolist(), true_theta.tolist(), strict=True)
            ]
        else:
            made = [env.prepare(y) for y in targets]
        target = torch.stack([env.describe(v) for v in made])
        return volumes, source, target, true_on, true_theta

    def _chosen(self, on: list[list[bool]], theta: list[list[float]]) -> dict[str, float]:
        """Per axis with a range: the share of volumes it is on for, and its mean physical value there."""
        out: dict[str, float] = {}
        for name, local in self._quality.ranges.items():
            at = self._quality.axes.index(name)
            values = [local.physical(t[at]) for o, t in zip(on, theta, strict=True) if o[at]]
            out[f"quality_{name}_on"] = len(values) / len(on)
            out[f"quality_{name}_value"] = sum(values) / len(values) if values else math.nan
        return out

    def losses(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        volumes, source, target, true_on, true_theta = self._state_of(input_batch, target_batch)
        net, cfg = unwrap_model(self._generator), self._cfg
        if cfg.method == "regression":
            return regression_loss(net, self._quality, source, target, true_on, true_theta)
        return policy_gradient_loss(
            net, self._quality, volumes, source, target,
            samples=cfg.samples, step_cost=cfg.step_cost, entropy=cfg.entropy,
        )  # fmt: skip

    def predict(self, input_batch: torch.Tensor) -> torch.Tensor:
        """The input through the chain of the policy's mode: on if likelier than not, mean strength."""
        env, net = self._quality, unwrap_model(self._generator)
        volumes, source, target, _, _ = self._state_of(
            input_batch, cast(torch.Tensor, self.target_batch)
        )
        heads = net.heads(net(env.state(source, target)))
        on, theta = (heads.on.probs > 0.5).tolist(), heads.strength.mean.tolist()
        out = torch.stack([env.apply(v, o, t) for v, o, t in zip(volumes, on, theta, strict=True)])
        achieved = torch.stack([env.describe(v) for v in out])
        self.scores = {
            "quality_gap_closed": float(env.gap_closed(achieved, source, target).mean()),
            "quality_axes_on": sum(map(sum, on)) / len(on),
            **self._chosen(on, theta),
        }
        return out
