"""The loss template method and its helpers; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.mixins.utils import reduce_on_device


def _resolve_legacy_batch(batch: Any, kwargs: Mapping[str, Any]) -> Any:
    """F6 (2026-05-17 round 5) — resolve the ``batch`` dict from kwargs.

    Legacy strategies (mri_slam, diffeomorphic_recon, coord_kspace_gen,
    and others — see TODO/audit/smoke_audit_20260516.md §F6) declared
    ``_compute_losses_impl(self, batch, *args, **kwargs)`` because they
    intentionally read metadata from the batch dict (e.g.
    ``batch.get("subject_id")``, ``batch.get("velocity_field")``).

    The base orchestrator at ``BaseTrainingStrategy._compute_losses``
    calls the implementation with named kwargs:
    ``_compute_losses_impl(input_batch=..., target_batch=...,
    epoch=..., **kwargs)``. Under that calling convention, the
    legacy ``batch`` positional parameter is unbound (it doesn't
    match any kwarg name), producing
    ``TypeError: missing 1 required positional argument: 'batch'``.

    This helper centralizes the resolution logic the JEPA strategy
    already implements inline: look for ``batch`` first (the original
    kwarg name), then ``input_batch`` (the orchestrator's new name).
    Return whatever was found, or ``None`` if neither yields a dict.

    Returns:
        The resolved batch (typically a dict from the dataloader
        collate, but may also be a Tensor for legacy callers).
    """
    if isinstance(batch, dict):
        return batch
    # Use explicit ``is not None`` rather than ``a or b``: the values may be
    # tensors, and ``bool(multi_element_tensor)`` raises "Boolean value of
    # Tensor is ambiguous". (pick_present is the mixin-level SSOT for this,
    # but importing it here would create a base↔mixin cycle.)
    batch_kw = kwargs.get("batch")
    if batch_kw is None:
        batch_kw = kwargs.get("input_batch")
    return batch_kw


def sync_scheduled_loss_weights(self) -> None:
    """Publish ``loop_state.loss_weight_overrides`` into the loss computer.

    This is the single paradigm-agnostic seam for the ``loss_schedule:``
    feature. The training loop calls it each step BEFORE ``train_step`` so
    EVERY strategy (not just reconstruction) honors a dynamic loss
    curriculum: previously the override was copied only inside
    ``ReconstructionTrainingStrategy``, making the whole feature a silent
    no-op for GAN / diffusion / VAE / etc. while still logging fire events
    and writing provenance (CLAUDE.md pitfall #16). Calling it here, on the
    same ``self.loss_computer`` object the strategy later passes to
    ``compute(...)``, covers strategies regardless of whether they override
    ``train_step`` / ``_compute_losses`` / ``_compute_losses_impl``.

    No-op when the strategy owns no ``loss_computer`` or has no overrides
    (empty dict => static-config behavior). The computer consults the map
    first, uncached, in ``_get_loss_weight``.
    """
    loss_computer = getattr(self, "loss_computer", None)
    if loss_computer is None:
        return
    loop_state = getattr(self, "loop_state", None)
    loss_computer.scheduled_weights = getattr(loop_state, "loss_weight_overrides", None) or {}


def _compute_losses(
    self,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    epoch: int,
    **kwargs: Any,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Orchestrate loss computation with Automatic Mixed Precision (AMP).

    This template method wraps the strategy-specific `_compute_losses_impl`
    to ensure all operations occur within the correct AMP autocast context.
    It also handles fail-safes for missing total loss keys.

    Subclasses should typically override `_compute_losses_impl` instead of this method.

    Args:
        input_batch: The input tensor batch.
        target_batch: The target tensor batch.
        epoch: The current epoch index.
        **kwargs: Additional arguments passed to the implementation hook.

    Returns:
        A tuple containing:
            - `losses`: A dictionary of loss tensors (including `g_total_loss`).
            - `metrics_tensor`: A dictionary of additional metric tensors (currently empty).
    """
    # Initialize empty metrics tensor dict (will be populated by subclass)
    metrics_tensor: dict[str, torch.Tensor] = {}

    # Defensive: drop any duplicate ``input_batch`` / ``target_batch`` /
    # ``epoch`` keys that may have travelled in ``**kwargs`` from
    # upstream callers (e.g. a strategy that builds a ``batch`` dict
    # and passes both the dict AND its constituents). Passing them
    # again as keyword args would raise
    # ``TypeError: _compute_losses_impl() got multiple values for
    # argument 'input_batch'`` (observed 2026-05-14 smoke run on
    # ``configurable_unet``).
    for _dup in ("input_batch", "target_batch", "epoch"):
        kwargs.pop(_dup, None)

    with self.amp_helper.get_autocast_context():
        losses = self._compute_losses_impl(
            input_batch=input_batch,
            target_batch=target_batch,
            epoch=epoch,
            **kwargs,
        )

    # Normalize the total-loss key. Strategies historically used a
    # mix of "g_total_loss" / "g_loss_total" / "loss_total" / "total"
    # (per TODO/audit/07_strategies_v6_2_v6_3_exotic.md F2 + F18).
    # The pre-fix behaviour silently substituted ``torch.tensor(0.0)``
    # when the canonical key was missing, producing a zero gradient
    # that looks like training is happening — exactly the
    # CLAUDE.md #9 silent fallback class. Now we accept any of the
    # synonyms but raise if NONE are present.
    # Renamed, not copied: a second key logs the total twice (#1687).
    for synonym in ("g_loss_total", "loss_total", "total"):
        aliased = losses.pop(synonym, None)
        if aliased is not None:
            losses.setdefault("g_total_loss", aliased)
    if "g_total_loss" not in losses:
        raise ValueError(
            f"_compute_losses_impl returned no recognized total-loss key. "
            f"Expected one of {{'g_total_loss', 'g_loss_total', "
            f"'loss_total', 'total'}}; got {sorted(losses.keys())}. "
            "Strategies must include a scalar total loss for backprop."
        )

    self._ensure_declared_losses_present(losses, iteration=resolve_loop_iteration(self))
    return losses, metrics_tensor


def _handle_anomalies(
    self,
    losses: dict[str, torch.Tensor],
    metrics_tensor: dict[str, torch.Tensor],
    epoch: int,
) -> dict[str, torch.Tensor | float]:
    """Reduce each loss to a scalar, leaving tensors on the device.

    Runs every step, so no host transfer happens here; the training loop
    converts at its log gate (#707).
    """
    return {k: reduce_on_device(k, v) for k, v in losses.items()}
