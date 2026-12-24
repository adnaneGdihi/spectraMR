"""Linear mode connectivity between two weight sets (SPEC-LIFECYCLE-001 C4)."""

import copy
from collections.abc import Callable, Mapping
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict
from torch import nn

_EPS = 1e-12


class BarrierRefusedError(ValueError):
    """The barrier between two weight sets exceeds ``barrier.max_relative``."""


class BarrierResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    barrier: float
    relative: float  # barrier / max(|L(0)|, |L(1)|, eps), in loss space
    curve: tuple[float, ...]  # L(alpha) on the grid, loss space (lower is better)


def barrier_between_states(
    probe: nn.Module,
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
    evaluate: Callable[[nn.Module], Mapping[str, float]],
    *,
    metric: str,
    mode: Literal["min", "max"],
    grid: int,
) -> BarrierResult:
    """The barrier of two state dicts, interpolated into ``probe`` (one model instance).

    SPEC-LIFECYCLE-001 C4. ``grid`` forwards over one evaluation each; the host sync is inside
    ``evaluate``, once per grid point.
    """
    if grid < 3:
        raise ValueError(f"grid must be >= 3, got {grid}")
    if mode not in ("min", "max"):
        raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
    if set(a) != set(b):
        raise KeyError(f"weight sets differ in keys: {sorted(set(a) ^ set(b))[:5]}")
    sign = -1.0 if mode == "max" else 1.0
    alphas = [i / (grid - 1) for i in range(grid)]
    curve = []
    for alpha in alphas:
        mixed = {
            k: torch.lerp(v, b[k].to(v.device, v.dtype), alpha) if v.is_floating_point() else v
            for k, v in a.items()
        }
        probe.load_state_dict(mixed, strict=True)
        curve.append(sign * float(evaluate(probe)[metric]))
    ends = (curve[0], curve[-1])
    bump = max(
        loss - ((1.0 - alpha) * ends[0] + alpha * ends[1]) for alpha, loss in zip(alphas, curve, strict=True)
    )
    scale = max(abs(ends[0]), abs(ends[1]), _EPS)
    return BarrierResult(barrier=bump, relative=bump / scale, curve=tuple(curve))


def linear_mode_barrier(
    a: nn.Module,
    b: nn.Module,
    evaluate: Callable[[nn.Module], Mapping[str, float]],
    *,
    metric: str,
    mode: Literal["min", "max"],
    grid: int,
) -> BarrierResult:
    """``max over alpha of [L(alpha) - ((1 - alpha) L(0) + alpha L(1))]`` on ``grid`` points.

    ``L`` is ``evaluate(...)[metric]``, negated when ``mode == "max"``; the grid includes both
    endpoints. SPEC-LIFECYCLE-001 C4. ``grid`` forwards over one val pass each, one host sync
    per grid point; one deep copy of ``a`` is the probe.
    """
    with torch.no_grad():
        return barrier_between_states(
            copy.deepcopy(a), a.state_dict(), b.state_dict(), evaluate,
            metric=metric, mode=mode, grid=grid,
        )  # fmt: skip
