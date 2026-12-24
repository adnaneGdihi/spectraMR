"""The periodic metrics row: CSV and TensorBoard."""

from __future__ import annotations

import logging

from spectramr.core.seeding import seed_stamp
from spectramr.pipelines.training.loop.context import LoopContext
from spectramr.pipelines.training.loop.csv_columns import lr_column_name
from spectramr.pipelines.training.loop.csv_rows import (
    _CsvRowSink,
    classify_discarded_keys,
    host_logged_scalars,
    read_scheduler_lr,
)

logger = logging.getLogger(__name__)


def log_train_row(ctx: LoopContext, iteration) -> None:
    csv_discarded_keys_warned = ctx.csv_discarded_keys_warned
    csv_empty_lr_warned = ctx.csv_empty_lr_warned
    csv_fieldnames = ctx.csv_fieldnames
    csv_file = ctx.csv_file
    csv_sink = ctx.csv_sink
    epoch = ctx.epoch
    exit_stack = ctx.exit_stack
    is_first_iteration = ctx.is_first_iteration
    is_last_iteration = ctx.is_last_iteration
    log_interval = ctx.log_interval
    logging_service = ctx.logging_service
    loss_row_every = ctx.loss_row_every
    losses_history = ctx.losses_history
    pbar = ctx.pbar
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    tb_writer = ctx.tb_writer
    if iteration % log_interval == 0 or is_first_iteration or is_last_iteration:
        # THE converter. `get_last_metrics` returns on-device tensors (#707)
        # so this gate is the only host transfer; a per-tensor `.item()` would
        # drain the queue once per metric.
        #
        # Real scalars go in one fused transfer; anything else keeps the
        # per-item path so this stays value-identical to a per-tensor `.item()`
        # (a multi-element or complex tensor must still raise rather than
        # being silently reduced).
        # Windows are drained only when a CSV row is due, so a row covers every
        # step since the previous row even when rows are sparser than this gate.
        loss_row_due = iteration % loss_row_every == 0 or is_first_iteration or is_last_iteration
        losses_scalar, window_keys = host_logged_scalars(
            losses_history, strategy, drain_windows=loss_row_due
        )

        # Log current learning rate(s) from schedulers
        if pipeline.schedulers:
            for sched_name, sched in pipeline.schedulers.items():
                current_lr, lr_missing_reason = read_scheduler_lr(sched)
                if current_lr is not None:
                    losses_scalar[lr_column_name(sched_name)] = current_lr
                elif sched_name not in csv_empty_lr_warned:
                    # Warn ONCE per scheduler, mirroring the discarded-key
                    # set below -- this is per-row code, and the condition
                    # is a property of the scheduler, so it would otherwise
                    # repeat every iteration for the whole run.
                    csv_empty_lr_warned.add(sched_name)
                    logger.warning(
                        "[Pipeline] Scheduler %r yields no learning rate, so the "
                        "promised CSV column %r will stay empty for this run: %s. "
                        "The header names a column for every entry of "
                        "pipeline.schedulers, so an empty one means the emitter "
                        "and the header resolver disagree.",
                        sched_name,
                        lr_column_name(sched_name),
                        lr_missing_reason,
                    )

        pbar.set_postfix(
            lambda: {
                k: f"{v:.4f}"
                for k, v in losses_scalar.items()
                if "loss" in k.lower() or "psnr" in k.lower()
            }
        )

        # CSV Logging - append to existing file with initialized fieldnames
        if csv_file is not None and csv_fieldnames is not None and loss_row_due:
            csv_data = {"iteration": iteration, "epoch": epoch, **losses_scalar, **seed_stamp()}

            # DEBUG only: a configured loss absent from losses_scalar becomes
            # an empty cell (``extrasaction="ignore"``), the intended form of
            # "not computed this iteration", so it is not warned about.
            if iteration <= 100 and logging_service is not None:
                logging_service.log_debug(
                    f"[CSV] Iteration {iteration}: "
                    f"losses_dict_keys={list(losses_scalar.keys())}, "
                    f"csv_fieldnames={len(csv_fieldnames)} fields"
                )

            # `extrasaction="ignore"` silently DROPS any key with no
            # column, so a divergence between the header resolver and what
            # the loop actually computes costs real measured data with no
            # trace. `_csv_metric_names` mirrors the producer's precedence,
            # and this check keeps the discard direction loud: VALUES WITH
            # NO COLUMN are unrecoverable, unlike columns with no value.
            discarded = set(csv_data) - set(csv_fieldnames)
            new_discarded = discarded - csv_discarded_keys_warned
            if new_discarded:
                csv_discarded_keys_warned |= new_discarded
                # Classify, do NOT suppress. Every discarded key is still
                # named and still warned about, because every one of them IS
                # being thrown away -- that statement stays true for the
                # executor aliases too. What the split adds is the ability
                # to tell a DECIDED exclusion from a resolver disagreement,
                # which is the difference between a known cost and a bug. An
                # allowlist that silenced them would instead become a second,
                # unaudited owner of "which keys are known duplicates".
                known_aliases, unexplained = classify_discarded_keys(new_discarded)
                # A decided exclusion is reported, at info; only a resolver
                # disagreement is a warning (non-negotiable 4).
                emit = logger.warning if unexplained else logger.info
                emit(
                    "[Pipeline] %d computed value(s) have no column in "
                    "%s and are being DISCARDED: %s. The header is built "
                    "from the config at startup, so this means the header "
                    "resolver and the loop disagree -- the value is measured "
                    "and then thrown away. Columns present: %d."
                    "%s",
                    len(new_discarded),
                    getattr(csv_file, "name", csv_file),
                    sorted(new_discarded),
                    len(csv_fieldnames),
                    (
                        f" Of these, {known_aliases} are known step-executor "
                        f"aliases of a strategy-stamped total that IS in the "
                        f"header (no data is lost; excluded on purpose -- see "
                        f"_EXECUTOR_ALIAS_KEYS), leaving {unexplained} "
                        f"unexplained."
                        if known_aliases
                        else ""
                    ),
                )

            try:
                # Simply append the row with the pre-initialized fieldnames
                # No dynamic header rewriting - this prevents duplication
                if csv_sink is None:
                    csv_sink = _CsvRowSink(csv_file, csv_fieldnames)
                    if exit_stack is not None:
                        exit_stack.callback(csv_sink.close)
                csv_sink.write(csv_data)

            except Exception as e:
                if logging_service:
                    logging_service.log_warning(f"CSV write failed: {e}")

        # TensorBoard
        if tb_writer:
            tb_writer.scalars(losses_scalar, iteration, "train")
            # Every loss term on ONE axis. Separate charts cannot answer
            # "is the adversarial term drowning L1", which is the question
            # a multi-term objective is actually read for -- and the shape
            # a dead or warmup-gated term makes obvious.
            # Window diagnostics are not loss terms and may be NaN.
            tb_losses = {k: v for k, v in losses_scalar.items() if k not in window_keys}
            tb_writer.grouped_scalars("train/losses", tb_losses, iteration)
            # Weight/gradient DISTRIBUTIONS, on `logging.intervals.histogram`
            # (default every 1000 steps). A collapsed layer and a saturated
            # one can share a gradient norm but never share a shape, which
            # is what makes this readable where the scalar is not (#20).
            #
            # The writer checks the cadence BEFORE touching a parameter:
            # `add_histogram` copies each one to the host, so an ungated call
            # would be a GPU sync per parameter per step (non-negotiable #9).
            _hist_model = pipeline.models.get("generator")
            if _hist_model is not None:
                tb_writer.histograms(_hist_model, iteration, "train")
            # Flush to ensure metrics are written promptly
            if iteration % 100 == 0:
                tb_writer.flush()
    ctx.csv_discarded_keys_warned = csv_discarded_keys_warned
    ctx.csv_sink = csv_sink
