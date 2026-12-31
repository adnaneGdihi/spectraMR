"""Build a strategy's registered loss terms with the ``kwargs:`` of their loss-list entries."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
from torch import nn

from spectramr.models.losses.entry_kwargs import resolve_entry_kwargs
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.weights import listed_entry_kwargs

from .engine import LossTerm, StepContext
from .engine.terms import Term


def build_listed_losses(
    losses: Any,
    names: Iterable[str],
    device: Any,
    fixed: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, nn.Module]:
    """``name -> loss`` built from the entry kwargs in ``losses`` merged with ``fixed[name]``.

    With no entry for ``name`` the call is ``create_loss(name, **fixed[name])``.
    """
    fixed = fixed or {}
    return {
        name: create_loss(
            name, **resolve_entry_kwargs(name, listed_entry_kwargs(losses, name), fixed.get(name))
        ).to(device)
        for name in names
    }


def composite_recon_terms(strategy: Any) -> tuple[LossTerm, ...]:
    """The strategy's L1, SSIM and HFEN on the graded pair, at their live weights."""
    parts = (
        ("loss_l1", strategy.loss_l1, strategy._live_loss_weight("l1")),
        ("loss_ssim", strategy.loss_ssim, strategy._live_or_static_weight("ssim", strategy._lambda_ssim)),
        ("loss_hfen", strategy.loss_hfen, strategy._live_or_static_weight("hfen", strategy._lambda_hfen)),
    )
    return tuple(
        Term(name, lambda ctx, loss=loss: loss(ctx.graded.pred, ctx.target), weight)
        for name, loss, weight in parts
    )


def listed_loss(strategy: Any, name: str) -> nn.Module:
    """The registered loss ``name`` with the ``kwargs:`` of the arm's entry, built once per strategy."""
    built = strategy.__dict__.setdefault("_listed_losses", {})
    if name not in built:
        built.update(
            build_listed_losses(getattr(strategy.config, "losses", None), (name,), strategy.device)
        )
    return built[name]


def pair_term(
    strategy: Any,
    column: str,
    name: str,
    pair: Callable[[StepContext], tuple[torch.Tensor, ...]] | None = None,
) -> LossTerm:
    """The declared loss ``name`` on ``pair(ctx)``, by default the graded pair, logged as ``column``."""

    def of(ctx: StepContext) -> torch.Tensor:
        operands = (ctx.graded.pred, ctx.target) if pair is None else pair(ctx)
        return listed_loss(strategy, name)(*operands)

    return Term(column, of, name)
