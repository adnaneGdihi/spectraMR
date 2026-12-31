"""Applying the declared image-loss weights: the fold itself and the source-role fold.

Split out of :mod:`loss_folding`, which keeps the declarations, the skip sets and the weight
readers these functions consume.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.loss_folding import (
    _INLINE_MANAGED,
    declared_inline_losses,
    fold_weights,
    scheduled_overrides,
)
from spectramr.models.losses.weights import (
    LossWeightTable,
    canonical_loss_name,
)


def fold_builder_image_losses(
    env_losses: dict[str, Any] | None,
    table: LossWeightTable,
    scheduled: dict[str, float],
    pred: torch.Tensor,
    target: torch.Tensor,
    components: dict[str, torch.Tensor],
    inline_managed: frozenset[str] | None = None,
    *,
    iteration: int,
) -> torch.Tensor | None:
    """Fold the builder-composed declarative image losses onto an inline total.

    Args:
        env_losses: the ``env.losses`` map (``name -> nn.Module``); ``None``/empty
            returns ``None`` so inline-only arms stay byte-identical.
        table: the arm's :class:`LossWeightTable`, built once by the strategy.
        scheduled: dynamic ``loop_state.loss_weight_overrides`` (curriculum); a
            scheduled weight supersedes the static one, empty map = static behaviour.
        iteration: the live loop iteration, so the warm-up gate holds as it does in
            the loss computers.
        pred, target: the strategy's grad-carrying image pair.
        components: mutated in place — each folded term is written as
            ``loss_<name>`` (detached) and the weighted sum as ``loss_builder_aux``.
        inline_managed: canonical names this strategy computes inline, skipped so
            declaring them never double-counts. Defaults to :data:`_INLINE_MANAGED`
            (``l1``/``l2``); a strategy with extra inline terms passes
            ``_INLINE_MANAGED | {...}``. Declaring such a term on
            ``losses.image_losses`` is what lets the ``loss_schedule`` controller
            resolve its base weight through the SSOT (see
            :func:`~spectramr.models.losses.weights.resolve_loss_weight`) instead of
            raising mid-run — the term's value stays the strategy's to compute.

    Returns:
        The weighted sum of the folded terms (grad-carrying), or ``None`` when
        nothing folds. A builder loss that errors is raised, never silently dropped.
    """
    if not env_losses:
        return None
    skip = _INLINE_MANAGED if inline_managed is None else inline_managed
    extra: torch.Tensor | None = None
    for name, weight in fold_weights(env_losses, skip, table, scheduled, iteration):
        value = env_losses[name](pred, target)
        if isinstance(value, dict):
            # Explicit None checks, NOT `a or b`: a legitimately-zero loss tensor is
            # falsy, so `value.get("loss") or next(...)` would fold an arbitrary
            # diagnostic entry (e.g. a PSNR of 40) in place of the real 0.0 loss.
            picked = value.get("loss")
            if picked is None:
                picked = value.get("loss_total")
            if picked is None:
                picked = next(iter(value.values()))
            value = picked
        elif isinstance(value, (tuple, list)):
            value = value[0]
        components[f"loss_{name}"] = value.detach()
        term = weight * value
        extra = term if extra is None else extra + term
    if extra is not None:
        components["loss_builder_aux"] = extra.detach()
    return extra


#: Roles a declared image loss can take (mirrors ``LossComponentConfig.role``).
TARGET_ROLE = "target"
SOURCE_ROLE = "source"
#: Keys a loss may return its scalar under, in priority order.
_SCALAR_KEYS = ("loss", "loss_total", "spectral_total")


def declared_loss_roles(config: Any) -> dict[str, str]:
    """Canonical name -> role for the enabled ``losses.image_losses`` entries."""
    losses = getattr(config, "losses", None)
    entries = getattr(losses, "image_losses", None) or []
    return {canonical_loss_name(e.name): e.role for e in entries if e.enabled}


def _scalar(value: Any) -> torch.Tensor:
    if isinstance(value, dict):
        for key in _SCALAR_KEYS:
            if value.get(key) is not None:
                return value[key]
        return next(iter(value.values()))
    if isinstance(value, (tuple, list)):
        return value[0]
    return value


def fold_source_role_losses(
    env_losses: dict[str, Any] | None,
    roles: dict[str, str],
    table: LossWeightTable,
    scheduled: dict[str, float],
    pred: torch.Tensor,
    source: torch.Tensor,
    *,
    iteration: int,
) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
    """Weighted sum of the ``role: source`` image losses, compared against ``source``.

    Returns ``(extra, components)``: ``extra`` is the grad-carrying weighted sum (or
    ``None`` when nothing folds); ``components`` holds each term detached as
    ``loss_<name>``. Weights follow the same SSOT as :func:`fold_builder_image_losses`.
    """
    extra: torch.Tensor | None = None
    components: dict[str, torch.Tensor] = {}
    sources = {
        name: module
        for name, module in (env_losses or {}).items()
        if roles.get(canonical_loss_name(name)) == SOURCE_ROLE
    }
    for name, weight in fold_weights(sources, frozenset(), table, scheduled, iteration):
        value = _scalar(sources[name](pred, source))
        components[f"loss_{name}"] = value.detach()
        term = weight * value
        extra = term if extra is None else extra + term
    return extra, components


def unpaired_source_terms(
    owner: Any, pred: torch.Tensor, source: torch.Tensor
) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
    """Source-role fold for an unpaired strategy, after refusing any target-role loss.

    An unpaired batch has no pixel-aligned target, so a ``role: target`` image loss
    would compare against the wrong domain. That raises instead of folding silently.
    """
    env_losses = getattr(getattr(owner, "env", None), "losses", None) or {}
    roles = declared_loss_roles(owner.config)
    # A term the strategy computes inline (CUT's PatchNCE) has its own operands, not a target.
    inline = declared_inline_losses(type(owner)) or frozenset()
    env_losses = {n: m for n, m in env_losses.items() if canonical_loss_name(n) not in inline}
    targets = sorted(n for n in env_losses if roles.get(canonical_loss_name(n)) == TARGET_ROLE)
    if targets:
        raise ValueError(
            f"{type(owner).__name__} is unpaired, but losses.image_losses declares "
            f"{targets} with role 'target'. Set role: source on each loss that compares "
            "against the input, or remove it."
        )
    return fold_source_role_losses(
        env_losses,
        roles,
        owner._weight_table,
        scheduled_overrides(owner),
        pred,
        source,
        iteration=resolve_loop_iteration(owner),
    )
