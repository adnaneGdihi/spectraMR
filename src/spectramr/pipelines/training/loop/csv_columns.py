"""The columns the training metrics CSV promises."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def resolve_scheduler_lr_columns(pipeline: Any) -> frozenset[str]:
    """CSV columns for the per-scheduler learning rates this loop emits (#1682).

    The emission site writes ``losses_scalar[lr_column_name(sched_name)]`` for every
    entry of ``pipeline.schedulers``. Nothing in the config names those columns:
    the scheduler keys (``opt_g``, ``opt_d``, ``main``) are chosen by the
    optimization builder, so a config-derived header can never produce them and
    every emitted LR was discarded by ``extrasaction="ignore"``.

    Reading the same dict the emission site reads is what makes this exact
    rather than a guess. It is already final here: ``schedulers`` is assigned
    once at environment construction (``builders/environment.py:127``) and no
    site mutates it afterwards.

    The ``lr_`` prefix is NOT duplicated here: ``lr_column_name`` is the single
    owner of the spelling (non-negotiable 17), and both this resolver and the
    emission site call it. The earlier version of this docstring called the
    duplication necessary; it is not, and a second literal is exactly the
    divergence that discarded every LR column in the first place.
    """
    schedulers = getattr(pipeline, "schedulers", None) or {}
    return frozenset(lr_column_name(name) for name in schedulers)


def resolve_producer_declared_columns(strategy: Any) -> frozenset[str]:
    """CSV columns the STRATEGY declares because the config cannot name them.

    Most stamped keys are config-derivable -- a loss named in ``config.losses``
    is stamped under that same name. The exceptions are producers that rename
    between knob and metric: ``losses.reconstruction.lambda_pre_dc_kspace`` is
    stamped as ``pre_dc_kspace_l1``. No amount of config traversal bridges that
    rename, so the producer declares the key itself
    (``BaseTrainingStrategy.declared_metric_keys``).

    ``hasattr`` rather than a hard call because strategies are duck-typed here
    and the loop already treats ``get_last_metrics`` the same way; base returns
    an empty set, so an opted-out strategy is unaffected either route.

    A strategy that forwards its loss computer's components verbatim
    (``forwards_loss_components``) also gets the computer's
    ``stamped_component_keys``: the computer stamps them on every call, so the
    column is never promised empty (#2546).
    """
    keys: set[str] = set()
    if hasattr(strategy, "declared_metric_keys"):
        keys.update(strategy.declared_metric_keys())
    if getattr(type(strategy), "forwards_loss_components", False):
        keys.update(strategy.loss_computer.stamped_component_keys)
    return frozenset(keys)


def strategy_reports_train_metrics(strategy: Any) -> bool:
    """Whether the strategy writes ``train_*`` metrics; ``False`` drops those columns (#183)."""
    return bool(getattr(type(strategy), "reports_train_metrics", True))


def lr_column_name(scheduler_name: str) -> str:
    """The ``training_metrics.csv`` column carrying one scheduler's LR.

    ONE OWNER (non-negotiable 17). The header builder and the row producer each
    spelled this out, and the header simply never spelled it at all: the
    producer wrote ``lr_opt_g`` while the header promised no ``lr_*`` column, so
    ``extrasaction="ignore"`` discarded the entire learning-rate curve of every
    arm that has a scheduler. Two sites naming one column is how that happens;
    a helper both call is how it stops.
    """
    return f"lr_{scheduler_name}"


def lr_column_names(schedulers: Any) -> set[str]:
    """Every LR column implied by a ``pipeline.schedulers`` mapping.

    Takes the mapping the producer iterates rather than a config block, so the
    header cannot promise a scheduler the loop does not have (or miss one it
    does). Duck-typed and None-safe: a pipeline with no schedulers is normal.
    """
    return {lr_column_name(name) for name in (schedulers or {})}


def _csv_metric_names(metrics_dict: dict[str, Any]) -> set[str]:
    """Metric names that need a ``losses.csv`` column: exactly what the producer computes.

    The training computer selects through ``MetricsMixin._extract_metrics_from_config``,
    so the header asks the same function rather than mirroring it. The mirror had
    drifted twice: it kept a column for a flag naming an unregistered metric (a header
    nothing fills) and gave no column to the ``[psnr, ssim]`` default the computer
    falls back to (values measured and discarded).
    """
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        training_metric_names,
    )

    # The unbound resolver only keeps a warn-once flag on its receiver.
    return set(
        training_metric_names(
            MetricsMixin._extract_metrics_from_config(
                SimpleNamespace(), SimpleNamespace(**metrics_dict)
            )
        )
    )
