"""A small network from quality descriptors to which degradations to apply and how strongly."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.distributions import Bernoulli, Beta

from spectramr.models.registry import register_model

__all__ = ["DegradationPolicyNet", "PolicyHeads"]


class PolicyHeads(NamedTuple):
    on: Bernoulli
    strength: Beta
    value: torch.Tensor


@register_model(name="degradation_policy", training_mode="reconstruction")
class DegradationPolicyNet(nn.Module):
    """``[B, 3A]`` state to, per axis, an on/off logit and a Beta over the strength, plus a value."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        axes: Sequence[str] = (
            "complex_gaussian",
            "resolution_snr",
            "t2star_blur",
            "partial_fourier",
        ),
        attributes: Sequence[str] = ("ecfd", "pegc", "hfrw", "psdc"),
        hidden: int = 64,
        method: str = "policy_gradient",
        intensity_percentile: float = 99.0,
        severity_axes: Mapping[str, Mapping[str, Any]] | None = None,
        **_: object,
    ) -> None:
        super().__init__()
        self.axes, self.attributes = list(axes), list(attributes)
        self.method, self.intensity_percentile = method, float(intensity_percentile)
        self.severity_axes = {k: dict(v) for k, v in (severity_axes or {}).items()}
        self.n_axes = len(self.axes)
        self.body = nn.Sequential(
            nn.Linear(3 * len(self.attributes), hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actions = nn.Linear(hidden, 3 * self.n_axes)
        self.value = nn.Linear(hidden, 1)

    def get_extra_state(self) -> dict[str, object]:
        """What the weights mean; saved with them. ``severity_axes`` only when an axis has a range."""
        ranges = {"severity_axes": self.severity_axes} if self.severity_axes else {}
        return {
            "axes": self.axes,
            "attributes": self.attributes,
            "method": self.method,
            "intensity_percentile": self.intensity_percentile,
            **ranges,
        }

    def set_extra_state(self, state: dict[str, object]) -> None:
        mine = self.get_extra_state()
        if state != mine:
            names = sorted(state.keys() | mine.keys())
            differ = {k: (state.get(k), mine.get(k)) for k in names if state.get(k) != mine.get(k)}
            raise ValueError(
                f"these weights were trained for something else (saved, here): {differ}"
            )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        h = self.body(state)
        return torch.cat([self.actions(h), self.value(h)], dim=-1)

    def heads(self, out: torch.Tensor) -> PolicyHeads:
        logit, a, b = out[:, :-1].split(self.n_axes, dim=-1)
        alpha, beta = (nn.functional.softplus(v) + 1.0 for v in (a, b))
        return PolicyHeads(Bernoulli(logits=logit), Beta(alpha, beta), out[:, -1])
