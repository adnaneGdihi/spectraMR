"""Stage 3 of the validation metric pass: loss terms."""

from typing import Any

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    validation_loss_key,
)
from spectramr.infrastructure.training.strategies.mixins.validation_objective import (
    validation_objective,
)
from spectramr.models.losses.computers.unified_diffusion_reconstruction import _call_safe_loss


def loss_terms(self, ctx):
    _rung_acquired = ctx._rung_acquired
    _rung_mask = ctx._rung_mask
    batch_data = ctx.batch_data
    batch_idx = ctx.batch_idx
    hr_fakes_for_metrics = ctx.hr_fakes_for_metrics
    input_batch = ctx.input_batch
    loss_pred = ctx.loss_pred
    loss_target = ctx.loss_target
    timestep = ctx.timestep
    metrics = {}

    env_losses = {}
    if hasattr(self, "context") and self.context and hasattr(self.context, "loss_fn"):
        env_losses = self.env.losses if self.env else {}

    val_loss = torch.tensor(0.0, device=hr_fakes_for_metrics.device)
    if env_losses:
        # `_call_safe_loss` signature-filters on the CALLEE's parameter
        # names, so each term receives only the physics kwargs it declares
        # and both keys here are load-bearing: without `smaps`
        # `sense_adjoint_l1` early-returns 0.0, and without `mask`
        # `null_space_content` raises rather than scoring an empty null
        # space. The coil maps need only ONE spelling -- `_call_safe_loss`
        # re-files them under whichever alias a term declares. This dict is
        # hand-built and so a NARROWER surface than `_compute_losses_impl`'s
        # kwargs; a key added there and not here gives a term that trains
        # and then raises in validation.
        loss_kwargs: dict[str, Any] = {
            "smaps": getattr(self, "_current_smaps", None),
            "mask": _rung_mask,
            # The rung index, as training passes it: ``ring_rung_normalized_l1`` needs it.
            "timesteps": timestep,
        }
        if _rung_acquired is not None:
            loss_kwargs["acquired"] = _rung_acquired
        for loss_name, loss_fn in env_losses.items():
            if not callable(loss_fn):
                continue
            loss_val = _call_safe_loss(loss_fn, loss_pred, loss_target, **loss_kwargs)
            if isinstance(loss_val, torch.Tensor):
                weight = self._get_loss_weight(loss_name, iteration=resolve_loop_iteration(self))
                val_loss = val_loss + weight * loss_val
                metrics[validation_loss_key(loss_name)] = loss_val.detach()
    else:
        # No declared image loss: the objective is the loss computer's own, via the one owner.
        val_loss = validation_objective(
            self,
            input_batch,
            loss_target,
            loss_pred,
            {"timesteps": timestep},
            batch_data,
            batch_idx=batch_idx,
        )

    val_loss_scalar = val_loss.detach() if isinstance(val_loss, torch.Tensor) else float(val_loss)
    metrics["val_loss"] = val_loss_scalar
    metrics["g_total_loss"] = val_loss_scalar
    ctx.metrics = metrics
