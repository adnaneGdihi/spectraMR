"""Histogram matching to the 64 mT scans of a protocol: grey values move, nothing else does."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from spectramr.infrastructure.physics.low_field.protocols import LowFieldProtocol

__all__ = ["QUANTILES", "HistogramStep"]

#: Levels of ``LowFieldContrast.histogram``.
QUANTILES = (
    0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6,
    0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0,
)  # fmt: skip


class HistogramStep:
    """The rising map that gives the brain the mean histogram of the protocol's real scans.

    The map is set inside the brain and used everywhere; 0 stays 0. The real histogram holds the
    scan's noise and blur, so neither is added again.
    """

    provides = ("noise", "resolution", "contrast")

    def __init__(self, protocol: LowFieldProtocol, contrast: str) -> None:
        self._histogram = protocol.contrast(contrast).histogram
        self._use = {"contrast": contrast, "protocol": protocol.name}
        if not self._histogram.values:
            raise ValueError(f"{protocol.name} {contrast} has no measured histogram")

    def refuse_people(self, people: Iterable[str], *, use: str) -> None:
        """Only a mean over people was kept, so there is nobody to refuse."""

    def refuse_use(self, *, contrast: str, protocol: str) -> None:
        if self._use != {"contrast": contrast, "protocol": protocol}:
            raise ValueError(f"this histogram is of {self._use}, not {contrast} of {protocol}")

    def __call__(self, volume: torch.Tensor, *, seed: int, brain: torch.Tensor) -> torch.Tensor:
        """``volume`` ``[S, H, W]`` over nothing in particular; the result has brain mean about 1."""
        inside = volume[brain].double()
        levels = torch.tensor(QUANTILES, dtype=torch.float64, device=volume.device)
        ordered = inside.sort().values
        where = levels * (ordered.numel() - 1)
        low = where.floor().long()
        high = (low + 1).clamp_max(ordered.numel() - 1)
        source = torch.lerp(ordered[low], ordered[high], where - low)
        zero = source.new_zeros(1)
        target = torch.tensor(self._histogram.values, dtype=torch.float64, device=volume.device)
        xs, ys = torch.cat([zero, source]), torch.cat([zero, target])
        value = volume.double().clamp(max=xs[-1])
        i = torch.searchsorted(xs, value.contiguous()).clamp(1, len(xs) - 1)
        width = (xs[i] - xs[i - 1]).clamp_min(1e-12)
        out = ys[i - 1] + (value - xs[i - 1]) / width * (ys[i] - ys[i - 1])
        return out.to(volume.dtype)

    def stamp(self) -> dict[str, Any]:
        return {"status": "SIMULATED", "step": "histogram", "people": self._histogram.people,
                "provides": list(self.provides), **self._use}  # fmt: skip
