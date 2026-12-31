"""The iteration-based training loop as a constructable unit (``TrainingLoop``).

``TrainingLoop`` is the seam that the config-driven ``run_training_pipeline``, the
scripting ``fit()`` path, and the sanity-check path all route through — *one* loop, one
entry point. ``run()`` drives ``_execute_training_loop``, defined in
:mod:`spectramr.pipelines.training.loop.execute` with its stages.

Home: this lives in ``pipelines/`` (not ``infrastructure/training/``) on purpose.
The loop is *orchestration* — it drives the resolved strategy + ``TrainingEnvironment``
+ injected services through iterations, which is a pipelines concern — and the
pipelines home keeps the loop in the same layer as the loop stages it drives
(``infrastructure`` may not import ``pipelines``, so a delegating/helper-sharing
loop cannot live there).
"""

from __future__ import annotations

import logging
from contextlib import ExitStack
from typing import Any

from spectramr.data.plane.device_checks import discard
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.strategies.lifecycle import (
    StrategyEpochHookDriver,
)
from spectramr.pipelines.training.loop.cadence import _set_optimizer_eval_mode
from spectramr.pipelines.training.loop.cascade import _drain_cascade_rows
from spectramr.pipelines.training.loop.execute import _execute_training_loop
from spectramr.pipelines.training.validation.images import _drain_validation_images

# Each name is looked up here at call time, so a test patches it on this module.
from spectramr.pipelines.training.validation.run import _run_validation

logger = logging.getLogger(__name__)


class TrainingLoop:
    """The training loop, holding its collaborators for a single ``run()`` call.

    Construct with the resolved strategy, the ``TrainingEnvironment`` (``pipeline``),
    the frozen ``TrainingSettings`` (``config``), the model-type label, and the
    injected services; then ``run(start_iteration=…)`` drives the iteration loop
    and returns the pipeline result dict (``success`` / ``best_metrics`` / …).
    """

    def __init__(
        self,
        strategy: Any,
        pipeline: Any,
        config: Any,
        model_type: str,
        *,
        tb_writer: Any = None,
        logging_service: Any = None,
        output_paths: Any = None,
        checkpoint_service: Any = None,
        metrics_service: Any = None,
        is_sanity_check: bool = False,
    ) -> None:
        self.strategy = strategy
        self.pipeline = pipeline
        self.config = config
        self.model_type = model_type
        self.tb_writer = tb_writer
        self.logging_service = logging_service
        self.output_paths = output_paths
        self.checkpoint_service = checkpoint_service
        self.metrics_service = metrics_service
        self.is_sanity_check = is_sanity_check

    def run(
        self,
        *,
        start_iteration: int = 0,
        early_stopping_state: dict[str, Any] | None = None,
        condition_state: dict[str, Any] | None = None,
        resumed_from: str | None = None,
    ) -> dict[str, Any]:
        """Run the iteration loop; returns the pipeline result dict."""
        try:
            with ExitStack() as exit_stack:
                return _execute_training_loop(
                    self.strategy,
                    self.pipeline,
                    self.config,
                    self.model_type,
                    tb_writer=self.tb_writer,
                    logging_service=self.logging_service,
                    output_paths=self.output_paths,
                    checkpoint_service=self.checkpoint_service,
                    metrics_service=self.metrics_service,
                    is_sanity_check=self.is_sanity_check,
                    start_iteration=start_iteration,
                    early_stopping_state=early_stopping_state,
                    condition_state=condition_state,
                    resumed_from=resumed_from,
                    exit_stack=exit_stack,
                )
        finally:
            # The loop attaches its NonFiniteMonitor to the executor; detaching on
            # every exit, a raise included, restores the executor's synchronous
            # guard for any later caller instead of a monitor nobody reads.
            executor = getattr(self.strategy, "step_executor", None)
            if executor is not None:
                executor.nonfinite_monitor = None
            # An ablation trains its variants in one process: the next run owes nothing for this one.
            discard()

    def evaluate(
        self,
        *,
        iteration: int = 0,
        epoch: int = 0,
        csv_file: Any = None,
        split: str = "val",
        record: bool = True,
        publish_cascade: bool = True,
    ) -> dict[str, float]:
        """Run one validation pass and return the aggregated metrics.

        ``publish_cascade=False`` clears the tall cascading rows without writing them to the
        run's cascading CSV; nothing writes them elsewhere, so a sampler-sweep point drops them.

        The ``run()`` peer for the scripting ``Trainer.evaluate``: it drives the
        SAME ``_run_validation`` the training loop invokes at each
        ``eval_interval`` (eval mode + EMA-swap, **no optimizer steps**), so the
        reported metrics match in-training validation exactly. The data is the
        env's ``data_loaders[split]`` (the SSOT) — not a parameter, because the
        ``TrainingEnvironment`` is frozen; ``Trainer.evaluate`` builds the env
        with the caller's loader under the ``"val"`` key.
        """
        generator = self.pipeline.generator
        was_training = getattr(generator, "training", False)
        generator.eval()
        # The in-loop validation grades a schedule-free run at its averaged
        # weights; a standalone eval must grade the same point.
        _set_optimizer_eval_mode(self.pipeline, train=False)
        # #1353: a standalone eval drives the same validation, so it drives the
        # same lifecycle pair. Its own driver instance -- ``evaluate()`` is an
        # entry point in its own right, not a step of a run, so its first-fire
        # log line belongs to it and its epoch pair is (correctly) never opened.
        lifecycle = StrategyEpochHookDriver(self.strategy)
        lifecycle.begin_validation()
        try:
            metrics = _run_validation(
                self.pipeline,
                self.strategy,
                iteration,  # 0 for a standalone eval; the resumed step under --validate-only
                epoch,
                self.logging_service,
                output_paths=self.output_paths,
                # A test pass, or an unrecorded re-score (``record=False``), must not
                # write into the validation curves or images.
                metrics_service=self.metrics_service if split == "val" and record else None,
                tb_writer=self.tb_writer if split == "val" and record else None,
                csv_file=csv_file,
                split=split,
            )
        except BaseException:
            discard()
            raise
        finally:
            # Drain here too (#697). A standalone eval runs the SAME cascade at
            # the same GPU cost; without this the rows sit on the strategy until
            # the next in-training validation absorbs them into its own sweep --
            # measurements computed and silently discarded, which is the failure
            # class the tall record exists to remove. In `finally` so a raising
            # validation cannot leave one eval's rows to be published later under
            # a different caller's iteration.
            _drain_cascade_rows(
                self.strategy,
                self.metrics_service if publish_cascade else None,
                iteration=iteration,
                epoch=epoch,
                logging_service=self.logging_service if publish_cascade else None,
                is_main_process=RankUtility.is_main_rank(),
                fingerprinted=split == "val" and record,
            )
            # Queued PNGs must exist (and a last-batch write error surface) before a
            # caller reads them; the worker thread must not outlive the call.
            _drain_validation_images(self.metrics_service, self.logging_service)
            # Restore the prior mode so evaluate() is side-effect-free on the
            # model (a caller may evaluate mid-training and keep training).
            if was_training:
                generator.train()
                _set_optimizer_eval_mode(self.pipeline, train=True)
        # Outside the ``finally``: a validation that raised produced no metrics,
        # and ``on_validation_end`` promises the aggregated ones. Reporting {} to
        # a hook that freezes stages on "no improvement" would let a crash read
        # as a plateau.
        lifecycle.end_validation(metrics)
        return metrics or {}
