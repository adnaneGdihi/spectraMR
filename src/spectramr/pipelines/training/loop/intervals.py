"""Logging, evaluation and loss-row cadences resolved once before the loop."""

from __future__ import annotations

import logging

from spectramr.config.schemas.loss_logging import resolve_loss_row_every
from spectramr.config.schemas.validation import validation_declared_off
from spectramr.pipelines.training.loop.context import LoopContext

logger = logging.getLogger(__name__)


def resolve_loop_intervals(ctx: LoopContext) -> None:
    budget_source = ctx.budget_source
    config = ctx.config
    max_iterations = ctx.max_iterations
    log_interval = config.logging.intervals.log
    loss_row_every = resolve_loss_row_every(config.loss_logging, log_interval)

    # An arm whose entire budget is shorter than its logging cadence gets a
    # two-point curve: the gate below logs the first and last iteration
    # unconditionally and nothing between. Measured on
    # `experiment_11_attention_none` (`logging.intervals.log: 5000`); a
    # configuration mistake worth naming rather than absorbing.
    #
    # WARNING rather than INFO, deliberately: `LoggingService.setup` clamps every
    # logger AND handler to `logging.sinks.level`, which is `warning` on the arms
    # this was found on, so an INFO here would be discarded precisely where it is
    # needed.
    if log_interval > 0 and max_iterations < log_interval:
        logger.warning(
            "[Pipeline] logging.intervals.log=%d exceeds this run's whole budget "
            "of %d iterations, so the periodic metrics gate can never fire. The "
            "first and last iterations are logged unconditionally, so the metrics "
            "CSV and the train TensorBoard scalars will hold 2 points rather than "
            "0 -- but set logging.intervals.log to at most %d for a readable curve.",
            log_interval,
            max_iterations,
            max(1, max_iterations // 10),
        )

    # The same failure mode one interval down: `metrics.train_metric_interval`
    # (schema default 100) gates `MetricsMixin._compute_training_metrics`, which
    # also fires on the first and final iteration, so a budget under that
    # cadence yields a two-point `train_*` curve. Measured on
    # `experiment_11_attention_none` at `max_iterations: 40`.
    #
    # WARNING for the same reason as the block above: `LoggingService.setup`
    # clamps every logger AND handler to `logging.sinks.level`.
    train_metric_interval = (
        getattr(config.metrics, "train_metric_interval", 0)
        if getattr(config, "metrics", None) is not None
        else 0
    )
    if train_metric_interval > 0 and max_iterations < train_metric_interval:
        logger.warning(
            "[Pipeline] metrics.train_metric_interval=%d exceeds this run's whole "
            "budget of %d iterations, so the periodic train-metric gate can never "
            "fire on its own. The first and last iterations are now computed "
            "unconditionally, so the `train_*` columns will hold 2 points rather "
            "than 0 -- but set metrics.train_metric_interval to at most %d for a "
            "readable curve.",
            train_metric_interval,
            max_iterations,
            max(1, max_iterations // 10),
        )
    eval_interval = (
        config.validation.schedule.interval_steps if config.validation else max_iterations
    )
    eval_on_epoch = config.validation.schedule.on_epoch if config.validation else False
    # Declared off: the data builder attached no val loader on purpose, so the absence is
    # not worth a warning at each eval time (#673).
    _validation_declared_off = validation_declared_off(config.validation)
    # The N of epoch-based mode (#711).
    eval_interval_epochs = config.validation.schedule.interval_epochs if config.validation else 1

    # %-style, not an f-string: the source strings are built above and this line
    # is the one every arm prints, so lazy formatting is the cheap default.
    logger.info(
        "[Pipeline] Starting training for %d iterations (budget source: %s)...",
        max_iterations,
        budget_source,
    )
    ctx._validation_declared_off = _validation_declared_off
    ctx.eval_interval = eval_interval
    ctx.eval_interval_epochs = eval_interval_epochs
    ctx.eval_on_epoch = eval_on_epoch
    ctx.log_interval = log_interval
    ctx.loss_row_every = loss_row_every
