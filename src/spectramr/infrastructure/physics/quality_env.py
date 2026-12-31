"""The degradation chain as an environment: act on a volume, describe it, score the gap.

The native chain takes one strength per call, so volumes are looped over; nothing is differentiable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from spectramr.config.schemas.severity_axes import SeverityAxis
from spectramr.core import native_extension
from spectramr.infrastructure.physics.chain_fitter import apply_chain
from spectramr.infrastructure.physics.quality_descriptors import (
    measure_attributes,
    normalise_intensity,
    validate_attributes,
)
from spectramr.infrastructure.physics.severity_local import LocalSeverity

__all__ = ["QualityEnv", "chain_links", "range_records"]


def range_records(ranges: Mapping[str, SeverityAxis]) -> dict[str, dict[str, Any]]:
    """The ranges as they are saved with a network's weights."""
    return {name: axis.model_dump(mode="json") for name, axis in ranges.items()}


def chain_links(
    axes: Sequence[str],
    on: Sequence[float],
    theta: Sequence[float],
    ranges: Mapping[str, LocalSeverity],
) -> list[Any]:
    """The links of the axes switched on; the strength of an axis with a range runs over that range."""
    lib = native_extension.extension_submodule("quality env", "degradation_chain")
    links = []
    for axis, chosen, strength in zip(axes, on, theta, strict=True):
        if not chosen:
            continue
        t, local = min(1.0, max(0.0, float(strength))), ranges.get(axis)
        if local is None:
            links.append(lib.ChainLink(axis, t))
        else:
            links.append(
                lib.ChainLink(axis, local.native_theta(t), options=local.degrader_kwargs())
            )
    return links


class QualityEnv:
    """Chains over ``axes`` (in that order) on ``[S, H, W]`` volumes, judged on ``attributes``."""

    def __init__(
        self,
        axes: Sequence[str],
        attributes: Sequence[str],
        *,
        percentile: float,
        seed: int,
        severity_axes: Mapping[str, SeverityAxis] | None = None,
    ) -> None:
        self._chain = native_extension.extension_submodule("quality env", "degradation_chain")
        self.axes, self.attributes = list(axes), list(attributes)
        validate_attributes(self.attributes)
        ranges = severity_axes or {}
        self.ranges = {name: LocalSeverity.resolve(name, ranges[name]) for name in ranges}
        self.percentile, self.seed, self.calls = percentile, seed, 0

    def prepare(self, volume: torch.Tensor) -> torch.Tensor:
        return normalise_intensity(volume.abs().float(), self.percentile)

    def apply(
        self, volume: torch.Tensor, on: Sequence[float], theta: Sequence[float]
    ) -> torch.Tensor:
        """``volume`` through the axes switched on; none on returns it unchanged."""
        links = chain_links(self.axes, on, theta, self.ranges)
        if not links:
            return volume
        self.calls += 1
        chain = self._chain.DegradationChain(links)
        return apply_chain(chain, volume.unsqueeze(1), seed=self.seed).squeeze(1)

    def describe(self, volume: torch.Tensor) -> torch.Tensor:
        values = measure_attributes(volume, attributes=self.attributes)
        # The residual is relative to the value, so 0 (nema_snr over an empty background) has none.
        if flat := {k: v for k, v in values.items() if not (math.isfinite(v) and v != 0.0)}:
            raise ValueError(f"descriptors that carry nothing on this volume: {flat}")
        return torch.tensor([values[k] for k in self.attributes], device=volume.device)

    @staticmethod
    def residual(achieved: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Relative error norm, the chain fitter's residual with its default weights."""
        return ((achieved - target) / target.abs().clamp_min(1e-12)).square().sum(-1).sqrt()

    def gap_closed(
        self, achieved: torch.Tensor, source: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Share of the input's distance to the target removed; -1 when it is doubled or worse."""
        start = self.residual(source, target).clamp_min(1e-6)
        return (1.0 - self.residual(achieved, target) / start).clamp(-1.0, 1.0)

    @staticmethod
    def state(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """``[B, 3A]``: both descriptors on a log scale and their relative difference."""

        def squash(x: torch.Tensor) -> torch.Tensor:
            return x.sign() * (x.abs() + 1e-6).log()

        diff = ((target - source) / source.abs().clamp_min(1e-6)).clamp(-5.0, 5.0)
        return torch.cat([squash(source), squash(target), diff], dim=-1)
