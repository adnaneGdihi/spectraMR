"""``val_loss``: the training objective on the validation batch, with one owner.

Both default validation paths (``ModelValidationMixin`` and ``MetricsMixin``) write the
value this module returns. It is the arm's declared loss list at its weights for the
live iteration, computed under ``no_grad``:

1. a strategy whose objective is a function of the prediction in hand answers through
   ``_validation_loss(...)`` (a tensor, or ``NotImplemented`` when that hook does not
   cover the class);
2. every other strategy runs its own ``_compute_losses`` on the validation batch under
   fixed draws, which is the training composition with no second copy to drift. That
   costs one extra forward, and only for a strategy with no prediction-based hook.

The second path re-runs code that was written to advance state (counters, caches of the
last prediction, acquired lines). A class names that state in ``validation_restored_state``
(plus its ``checkpointed_counters``); the owner snapshots it before the call and restores it
after, so validation never moves the schedule or the seams a later training step reads.

Terms whose inputs exist only inside the training forward are left out by name, never
silently: see ``UNEVALUATED_AT_VALIDATION``. ``val_loss`` is then "objective minus
those terms" for an arm that declares one.
"""

from __future__ import annotations

import contextlib
from collections import deque
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Any

import torch

from spectramr.core.metrics.sample_scores import KnownSampleMean
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.models.losses.weights import canonical_loss_name

from ..validation_rng import fixed_validation_draws
from .validation_context import fold_depth

__all__ = [
    "UNEVALUATED_AT_VALIDATION",
    "declared_unevaluated_terms",
    "restored_validation_state",
    "validation_objective",
]

#: Declared terms ``val_loss`` leaves out, with the reason. Each reads state the
#: training forward leaves behind, and validation runs windowed or chunked forwards that
#: overwrite it per chunk.
UNEVALUATED_AT_VALIDATION: Mapping[str, str] = MappingProxyType(
    {
        "deep_supervision": "reads the intermediate predictions of the training forward",
        "tall_locality": "reads the traversal of the last generator forward (per chunk)",
        "generator_auxiliary": "reads auxiliary_losses() of the last generator forward (per chunk)",
        "unit_gain": "needs one more generator forward; read change_gain instead",
    }
)


def _snapshot(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, deque)):
        return type(value)(_snapshot(v) for v in value)
    return value


def _restored_names(strategy: Any) -> tuple[str, ...]:
    cls = type(strategy)
    declared = [n for b in cls.__mro__ for n in b.__dict__.get("validation_restored_state", ())]
    return tuple(dict.fromkeys([*declared, *getattr(cls, "checkpointed_counters", ())]))


@contextlib.contextmanager
def restored_validation_state(strategy: Any) -> Iterator[None]:
    """Snapshot the state a strategy declares as validation-restored, and put it back on exit."""
    missing = object()
    saved = {n: _snapshot(getattr(strategy, n, missing)) for n in _restored_names(strategy)}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is not missing:
                setattr(strategy, name, value)


def declared_unevaluated_terms(strategy: Any) -> tuple[str, ...]:
    """The names in ``UNEVALUATED_AT_VALIDATION`` this arm declares, so ``val_loss`` is stamped as reduced."""
    declared: list[str] = []
    losses = getattr(getattr(strategy, "env", None), "losses", None) or {}
    names = {canonical_loss_name(n) for n in losses}
    declared.extend(n for n in UNEVALUATED_AT_VALIDATION if n in names)
    tall = getattr(getattr(strategy.config, "training", None), "tall_sr", None)
    if tall is not None and tall.lambda_locality > 0:
        declared.append("tall_locality")
    if callable(
        getattr(unwrap_model(getattr(strategy.env, "generator", None)), "auxiliary_losses", None)
    ):
        declared.append("generator_auxiliary")
    return tuple(declared)


def validation_objective(
    strategy: Any,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    prediction: torch.Tensor | None,
    batch_context: dict[str, Any] | None,
    batch_data: Any,
    *,
    batch_idx: int | None = None,
) -> torch.Tensor | KnownSampleMean:
    """The strategy's training objective on one validation batch, as a detached 0-d tensor;
    from a fit, the mean over the items that had a valid voxel.

    ``input_batch`` and ``target_batch`` are in the units ``train_step`` hands the loss
    (chains applied, complex interleaved); ``prediction`` is the generator output the
    caller already holds, or ``None`` when its path made no forward.
    """
    iteration = resolve_loop_iteration(strategy)
    with torch.no_grad():
        hook = getattr(strategy, "_validation_loss", None)
        total = NotImplemented
        if hook is not None:
            # The caller holds the prediction with depth folded into the batch; the hook
            # scores it against the pair in that same (B*D, C, H, W) layout.
            folded_input, folded_target = input_batch, target_batch
            if prediction is not None and prediction.ndim == 4:
                folded_input, folded_target = fold_depth(input_batch)[0], fold_depth(target_batch)[0]
            with fixed_validation_draws(target_batch.device, batch_idx):
                total = hook(
                    folded_input, folded_target, prediction, batch_context or {}, batch_data
                )
        if total is NotImplemented:
            total = _training_step_objective(
                strategy, input_batch, target_batch, batch_data, iteration, batch_idx
            )
    if isinstance(total, KnownSampleMean):
        return total
    if not isinstance(total, torch.Tensor):
        raise TypeError(
            f"{type(strategy).__name__} objective on the validation batch is "
            f"{type(total).__name__}, not a tensor."
        )
    return total.detach()


def _training_step_objective(
    strategy: Any,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    batch_data: Any,
    iteration: int,
    batch_idx: int | None,
) -> torch.Tensor:
    """``g_total_loss`` of the strategy's own ``_compute_losses`` on the validation batch."""
    loop_state = strategy.loop_state
    # autograd.grad returns gradients instead of accumulating .grad, so parameters stay clean.
    grad_mode = (
        torch.enable_grad()
        if getattr(strategy, "objective_needs_input_grad", False)
        else contextlib.nullcontext()
    )
    with (
        fixed_validation_draws(target_batch.device, batch_idx),
        restored_validation_state(strategy),
        grad_mode,
    ):
        losses, _ = strategy._compute_losses(
            input_batch,
            target_batch,
            loop_state.epoch,
            batch=batch_data,
            iteration=iteration,
            step=iteration,
        )
    return losses["g_total_loss"]
