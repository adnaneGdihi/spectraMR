"""The run's CPU profile: started with the loop, stamped into ``run_summary.json``."""

from __future__ import annotations

import logging

from spectramr.core import cpu_meter
from spectramr.core.cpu_demand import core_demand
from spectramr.core.topology import resolve_run_topology
from spectramr.data.builders.loader_plan import val_inherits_train_workers
from spectramr.pipelines.training.loop.context import LoopContext

logger = logging.getLogger(__name__)


def start_cpu_profile(ctx: LoopContext) -> None:
    cpu_meter.start()
    if ctx.exit_stack is not None:
        ctx.exit_stack.callback(cpu_meter.stop)


def finish_cpu_profile(ctx: LoopContext) -> None:
    """Stop the meter and store its record with the cores the next run should request."""
    profile = cpu_meter.stop()
    if profile is None:
        return
    granted = resolve_run_topology().to_dict()["cpus_per_rank"]
    data, val = ctx.config.data, ctx.config.validation
    train_threads = data.loader.num_workers
    inherits = val is None or val_inherits_train_workers(data, val)
    demand = core_demand(
        profile,
        granted,
        reserved_cores=data.loader.reserved_cores,
        loader_threads={
            "train": train_threads,
            "validation": train_threads if inherits else val.loader.num_workers,
        },
    )
    ctx.cpu_profile = {**profile, "demand": demand}
    if ctx.is_main_process and demand["recommended_cpus"] is not None:
        logger.info(
            "[CPU] used %.2f of %s cores per rank; %s. Request %d per rank next time.",
            demand["used_cpus_mean"],
            granted,
            demand["reason"],
            demand["recommended_cpus"],
        )
