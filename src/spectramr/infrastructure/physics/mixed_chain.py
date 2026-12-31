"""A degradation chain with learned steps between its physics axes, in the declared order.

The physics axes keep their severities (``links``, ``with_thetas``), so the fit searches around
the frozen steps. A chain without a learned step never becomes a :class:`MixedChain`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import torch

from spectramr.core import native_extension
from spectramr.infrastructure.physics.degrade_seam import degrade_chain

_chain = native_extension.extension_submodule("mixed chain", "degradation_chain")

__all__ = ["MixedChain", "Step"]


class Step(Protocol):
    """A frozen image-to-image step on ``[S, H, W]``."""

    def __call__(self, volume: torch.Tensor, *, seed: int) -> torch.Tensor: ...

    def stamp(self) -> dict[str, Any]: ...


class MixedChain:
    """``parts`` in order: an axis name with its severity, or a :class:`Step`."""

    def __init__(
        self, parts: Sequence[str | Step], thetas: Sequence[float] | None = None,
        requirements: Sequence[str] = (),
    ) -> None:  # fmt: skip
        self.parts, self._requirements = tuple(parts), tuple(requirements)
        axes = [p for p in self.parts if isinstance(p, str)]
        values = [0.5] * len(axes) if thetas is None else [float(t) for t in thetas]
        self.links = tuple(_chain.ChainLink(a, t) for a, t in zip(axes, values, strict=True))
        self.steps = tuple(p for p in self.parts if not isinstance(p, str))
        if not self.steps:
            raise ValueError("a chain without a learned step is a DegradationChain")
        self._stages = self._group()
        self._first: tuple[torch.Tensor, int, torch.Tensor] | None = None

    def _group(self) -> list[Any]:
        """Consecutive axes as one native chain, each learned step on its own."""
        stages: list[Any] = []
        links = iter(self.links)
        run: list[Any] = []
        for part in (*self.parts, None):
            if isinstance(part, str):
                run.append(next(links))
                continue
            if run:
                stages.append(_chain.DegradationChain(run, self._requirements))
                run = []
            if part is not None:
                stages.append(part)
        return stages

    def with_thetas(self, thetas: Sequence[float]) -> MixedChain:
        new = MixedChain(self.parts, thetas, self._requirements)
        new._first = self._first
        return new

    def warm(self, x: torch.Tensor, *, seed: int) -> None:
        """Run a leading learned step once; ``with_thetas`` copies then reuse it on this ``x``."""
        if not isinstance(self._stages[0], _chain.DegradationChain):
            self._first = (x, seed, self._run(0, x, seed))

    def _run(self, index: int, x: torch.Tensor, seed: int) -> torch.Tensor:
        stage = self._stages[index]
        if isinstance(stage, _chain.DegradationChain):
            return degrade_chain(stage, x, seed + index, requirements=self._requirements)
        return stage(x[:, 0], seed=seed + index)[:, None].contiguous()

    def apply(self, x: torch.Tensor, *, seed: int) -> torch.Tensor:
        """The chain on a ``(S, 1, H, W)`` magnitude; stage ``i`` draws from ``seed + i``."""
        if x.dim() != 4 or x.shape[1] != 1:
            raise ValueError(
                f"a chain with a learned step takes (S, 1, H, W); got {tuple(x.shape)}"
            )
        start = 0
        if self._first is not None and self._first[0] is x and self._first[1] == seed:
            x, start = self._first[2], 1
        for index in range(start, len(self._stages)):
            x = self._run(index, x, seed)
        return x

    def describe(self) -> list[dict[str, Any]]:
        """The entries in order, for the calibration artifact."""
        links = iter(self.links)
        return [
            {"axis": part, "theta": float(next(links).theta)}
            if isinstance(part, str)
            else {"learned_step": part.stamp()}
            for part in self.parts
        ]
