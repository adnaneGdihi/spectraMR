"""Build the condition controller before the first epoch, and drive it after each validation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

from spectramr.core.seeding import require_plan
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.condition_controller import SCHEDULE_LOG
from spectramr.infrastructure.training.condition_probe import ConditionProbe
from spectramr.infrastructure.training.condition_registry import create_condition_controller
from spectramr.pipelines.training.loop.context import LoopContext

logger = logging.getLogger(__name__)

_DATASET_INTERFACE = ("cells", "train_patients", "evaluation_digest", "bind_schedule")


def build_condition_controller(ctx: LoopContext) -> None:
    """Before ``build_data_iter``: that opens the first epoch, which reads restored state."""
    config = ctx.config.condition_controller
    dataset = getattr(ctx.train_loader, "dataset", None)
    scheduled = hasattr(dataset, "bind_schedule")
    ctx.condition_controller = None
    if config is None:
        if scheduled:
            raise ValueError(
                f"{type(dataset).__name__} draws its items from a condition schedule; "
                "declare a condition_controller block."
            )
        if ctx.condition_state is not None:
            raise ValueError(
                "the checkpoint holds condition controller state; this config declares none."
            )
        return
    if missing := [name for name in _DATASET_INTERFACE if not hasattr(dataset, name)]:
        raise ValueError(
            f"condition_controller is declared but the training dataset "
            f"({type(dataset).__name__}) lacks {missing}."
        )
    if config.type == "adaptive":
        _require_validation_cadence(ctx)
    dataset = cast(Any, dataset)  # not None: it has the whole interface
    run_dir = (ctx.output_paths or {}).get("run_output_dir")
    controller = create_condition_controller(
        config,
        cells=dataset.cells,
        train_patients=dataset.train_patients,
        epoch_items=len(dataset),
        evaluation_digest=dataset.evaluation_digest,
        plan=require_plan(),
        heldout_cells=getattr(dataset, "heldout_cells", ()),
        log_path=Path(run_dir) / SCHEDULE_LOG if run_dir and ctx.is_main_process else None,
    )
    if ctx.condition_state is not None:
        controller.load_state_dict(ctx.condition_state)
    elif ctx.start_iteration > 0:
        raise ValueError(
            "resuming with a condition_controller needs its state, which the checkpoint lacks."
        )
    dataset.bind_schedule(controller.book)
    write = getattr(dataset, "write_provenance", None)
    if write is not None and run_dir and ctx.is_main_process:
        write(Path(run_dir))
    ctx.condition_controller = controller
    ctx.strategy._condition_probe = ConditionProbe(controller)


def _require_validation_cadence(ctx: LoopContext) -> None:
    if not ctx.pipeline.data_loaders.get("val"):
        raise ValueError("condition_controller.type=adaptive needs a probe ('val') loader.")
    steps = ctx.train_loader_len
    gap = ctx.eval_interval
    if ctx.eval_on_epoch:
        gap = min(gap, ctx.eval_interval_epochs * steps)
    if gap > 2 * steps:
        raise ValueError(
            f"condition_controller.type=adaptive needs a validation at least every two epochs "
            f"({2 * steps} steps); this run validates every {gap}."
        )


def note_probe_epoch(ctx: LoopContext) -> None:
    """The data epoch the coming pass grades, which decides the introduced cells."""
    if ctx.condition_controller is not None:
        ctx.strategy._condition_probe.data_epoch = max(ctx.data_epoch, 0)


def drive_condition_controller(ctx: LoopContext) -> None:
    controller = ctx.condition_controller
    if controller is None or ctx.data_epoch < 0:  # a sanity check replays one batch
        return
    scores = ctx.strategy._condition_probe.take()
    # Rank 0 decides and every rank applies the same decision.
    decision = controller.decide(scores, ctx.data_epoch) if ctx.is_main_process else None
    controller.apply(RankUtility.broadcast_object(decision))
