"""Divergence stop, the per-step non-finite guard and the wall-clock yield."""

from __future__ import annotations

import logging
import time
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.nonfinite_monitor import NonFiniteVerdict
from spectramr.pipelines.divergence_report import log_divergence_state
from spectramr.pipelines.training.loop.context import LoopContext, StepOutcome

logger = logging.getLogger(__name__)


def _final_loss_scalar(losses_history: dict[str, Any]) -> float | None:
    """The run's last ``g_total_loss`` as a host float, or None when absent.

    The loop keeps losses on the device; this is the one host transfer of the
    total per run, made after the loop for the result dict and the summaries.
    """
    value = losses_history.get("g_total_loss")
    if value is None:
        return None
    return float(value.item() if isinstance(value, torch.Tensor) else value)


def _stop_on_divergence(
    verdict: NonFiniteVerdict,
    *,
    logging_service: Any,
    generator: Any,
    state_after: int,
    losses: dict[str, Any] | None = None,
) -> int:
    """Report a non-finite verdict and the model state; return the step it names.

    The verdict arrives one step late or at a resolve, so the scanned weights
    are those left after ``state_after``, which already include the update of
    the step the verdict names. ``losses`` is passed only when it holds that
    step's values, so the line can say whether the total was nan or inf.

    The caller breaks out of the loop. Every rank receives the same verdict at
    the same call (the monitor agrees it in-collective), so every rank breaks.
    """
    where = "on a peer rank" if verdict.on_peer_rank else f"in {', '.join(verdict.names)}"
    total = None if losses is None else losses.get("g_total_loss", losses.get("loss"))
    value = "" if total is None else f" (total = {float(total)})"
    if logging_service:
        logging_service.log_critical(
            f"❌ DIVERGENCE DETECTED at iteration {verdict.iteration}: non-finite loss "
            f"{where}{value}. Stopping training; that step's weights are never saved. "
            f"The state scan below is of the weights after iteration {state_after}."
        )
    log_divergence_state(unwrap_model(generator), state_after)
    return verdict.iteration


def check_divergence(ctx: LoopContext, iteration) -> StepOutcome | None:
    diverged_at = ctx.diverged_at
    is_sanity_check = ctx.is_sanity_check
    logging_service = ctx.logging_service
    losses_history = ctx.losses_history
    nonfinite_monitor = ctx.nonfinite_monitor
    pipeline = ctx.pipeline
    sanity_loss_trace = ctx.sanity_loss_trace
    sanity_phase_trace = ctx.sanity_phase_trace
    # Divergence guard: the total is recorded under a scaler too (the
    # executor's per-config guard defers to one), and end_step answers for
    # the previous step without a host sync. Unconditional -- never gated on
    # `detect_anomalies` -- and reached by every rank every step, because
    # end_step is a collective under a process group. The None-safe get
    # chain keeps a legitimate 0.0 g_total_loss from falling through.
    _quick_key = "g_total_loss" if "g_total_loss" in losses_history else "loss"
    _quick_loss = losses_history.get("g_total_loss", losses_history.get("loss"))
    if _quick_loss is not None:
        nonfinite_monitor.record(torch.as_tensor(_quick_loss), name=_quick_key)
    _verdict = nonfinite_monitor.end_step(iteration)
    if _verdict is not None:
        # losses_history is this step's, not the verdict's, so no value.
        diverged_at = _stop_on_divergence(
            _verdict,
            logging_service=logging_service,
            generator=pipeline.generator,
            state_after=iteration,
        )
        ctx.diverged_at = diverged_at
        return StepOutcome.STOP

    # Sanity mode only: record the loss trend (and a phase-coherence
    # component if the paradigm tracks one) for the end-of-run overfit
    # verdict. The .item() sync is acceptable because sanity mode is a
    # diagnostic, not a perf path.
    if is_sanity_check and _quick_loss is not None:
        sanity_loss_trace.append(
            _quick_loss.item() if isinstance(_quick_loss, torch.Tensor) else float(_quick_loss)
        )
        for _mk, _mv in losses_history.items():
            if "phase" in _mk.lower():
                sanity_phase_trace.append(
                    _mv.item() if isinstance(_mv, torch.Tensor) else float(_mv)
                )
                break
    ctx.diverged_at = diverged_at
    return StepOutcome.CONTINUE


def check_wall_clock(ctx: LoopContext, iteration) -> None:
    _wall_clock_every = ctx._wall_clock_every
    first_iteration = ctx.first_iteration
    is_main_process = ctx.is_main_process
    logging_service = ctx.logging_service
    max_iterations = ctx.max_iterations
    wall_clock_budget = ctx.wall_clock_budget
    wall_clock_yield = ctx.wall_clock_yield
    # Logging
    #
    # The periodic gate is NOT the whole condition. `logging.intervals.log`
    # defaults to 100 and arms set it as high as 5000, so any run shorter
    # than the cadence -- a smoke arm, a probe, a 40-step debug run, an
    # early-stopped sweep -- satisfied `iteration % log_interval == 0` zero
    # times and left `logs/training_metrics.csv` holding a header and no
    # rows, with the whole train scalar set suppressed alongside it, while
    # exiting successfully.
    #
    # The first and last iterations are therefore logged unconditionally, so
    # every run yields an interpretable curve. The widening is deliberately
    # bounded to two extra iterations rather than a coarser modulo, because
    # this gate is also the ONLY host transfer in the loop (#707) -- it
    # exists so `get_last_metrics` can return on-device tensors, and
    # non-negotiable 9 forbids a `.item()` per step. Two extra syncs per RUN
    # is not a hot-path cost; a smaller `log_interval` would be.
    is_first_iteration = iteration == first_iteration
    is_last_iteration = iteration == max_iterations

    # Rank 0 decides and BROADCASTS -- ranks that disagreed by one iteration
    # would deadlock, one entering the collective checkpoint save while the
    # others ran another step. The cadence is `_wall_clock_every`, resolved
    # above; it is deliberately not the logging gate's.
    if wall_clock_budget is not None and iteration % _wall_clock_every == 0:
        wall_clock_yield = bool(
            RankUtility.broadcast_object(wall_clock_budget.expired() if is_main_process else None)
        )
        if wall_clock_yield:
            logger.info(
                f"[WallClock] Allocation ends in "
                f"{wall_clock_budget.deadline - time.time():.0f}s; yielding at "
                f"iteration {iteration} of {max_iterations} after a final save."
            )
            if logging_service:
                logging_service.log_info(
                    f"[WallClock] Yielding at iteration {iteration}/{max_iterations}; "
                    "resume with the same command to continue."
                )
    ctx.is_first_iteration = is_first_iteration
    ctx.is_last_iteration = is_last_iteration
    ctx.wall_clock_yield = wall_clock_yield
