"""The iteration budget of a run and where it came from."""

from __future__ import annotations

import logging
from typing import Any

from spectramr.config.overrides import applied_override_paths
from spectramr.core.topology import resolve_run_topology
from spectramr.domain.exceptions import ConfigurationError
from spectramr.pipelines.training.loop.context import LoopContext

logger = logging.getLogger(__name__)


def resolve_iteration_budget(max_iterations: int, config: Any) -> int:
    """Apply ``training.iteration_budget_scope`` to the resolved loop bound.

    ``max_iterations`` has always been a **per-rank** bound: nothing on this
    path carries a ``world_size`` term -- not the loop range, not
    ``eval_interval``, not ``checkpoint_interval``, not any scheduler ``T_max``.
    Under ``torchrun --nproc_per_node=4`` each rank therefore runs the FULL
    count. The ranks do not split one experiment between them; they each run the
    whole experiment in lockstep, now also paying the ZeRO/DDP collectives at
    every accumulation boundary. Wall-clock is then *mathematically* >= the
    single-GPU run -- which is how an arm came to be slower on four GPUs than on
    one. Data parallelism buys effective batch (x N), never a shorter run.

    This function does not change that default. It makes it a **declared** choice
    and says out loud what the run is actually buying.

    Args:
        max_iterations: The fully-resolved per-rank bound.
        config: The frozen ``TrainingSettings``.

    Returns:
        The loop bound to use.

    Raises:
        ConfigurationError: ``global`` was requested (not supported yet -- see
            the message for the two independent reasons), or the scope is not a
            recognised value.
    """
    topology = resolve_run_topology()
    scope = getattr(config.training, "iteration_budget_scope", "per_rank")
    if scope == "global":
        raise ConfigurationError(
            "training.iteration_budget_scope: global is not supported yet.\n"
            "  Dividing the budget by world_size would be wrong:\n"
            "      Every iteration-keyed schedule would silently reshape. The\n"
            "      diffusion curriculum ramps as start_t + iteration*rate, so a\n"
            "      ramp that opens the full ladder 16% into a 30k-iteration run\n"
            "      opens it 64% into a 7.5k one -- the same rate, a different\n"
            "      experiment. The EMA horizon and validation cadence move the\n"
            "      same way. A correct 'global' mode must rescale those too.\n"
            "  Use per_rank (the default) and scale max_iterations yourself, or\n"
            "  fix #1163 and rescale the iteration-keyed schedules with it."
        )
    if scope != "per_rank":
        # Unreachable while the schema Literal holds. If it fires, the schema and
        # this consumer have drifted -- raise rather than degrade to a default.
        raise ConfigurationError(
            f"Unknown training.iteration_budget_scope={scope!r}; expected 'per_rank' or 'global'."
        )
    if topology.is_distributed and topology.is_rank_zero:
        logger.info(
            "[BUDGET] iteration_budget_scope=per_rank: each of the %d ranks runs "
            "all %d iterations. That is ~%dx the GPU-hours for ~1x the wall-clock; "
            "what you gain is effective batch (x%d), not a shorter run.",
            topology.world_size,
            max_iterations,
            topology.world_size,
            topology.world_size,
        )
    return max_iterations


def resolve_loop_budget(ctx: LoopContext) -> None:
    config = ctx.config
    is_sanity_check = ctx.is_sanity_check
    logging_service = ctx.logging_service
    pipeline = ctx.pipeline
    # Resolve the batch's non-spatial axis identity ONCE (C8).
    #
    # It belongs here rather than in the collate boundary because that boundary
    # sees tensors, not an arm: ``BatchAdapter.from_dict`` has no dataset_type
    # and no config to reach one from. It belongs OUTSIDE the loop because
    # ``resolve_axes_for`` walks the config, and per-batch config traversal is
    # exactly the hot-path work the training-loop rules forbid.
    #
    # ``None`` here means unresolved, so every consumer skips -- identical to the
    # behaviour before this field existed.
    from spectramr.data.axis_exposure import resolve_axes_for

    batch_axes = resolve_axes_for(getattr(config, "data", None))
    if batch_axes is not None:
        logger.info(
            "[AXES] batch axes resolved: %s",
            sorted(a.value for a in batch_axes) or "(none — positively declared)",
        )

    # Resolve Max Iterations
    # SSOT: config.training.max_iterations
    max_iterations = (
        config.training.max_iterations if config.training.max_iterations is not None else -1
    )

    # WHERE the budget came from, tracked in lockstep with the value so the
    # launch banner can name it. Printing the number alone is not enough: three
    # separate mechanisms can produce one, they disagree silently, and the log
    # is often the only artifact left when a run is questioned days later.
    #
    # The concrete failure this closes: a 4-GPU run of
    # `experiment_11_attention_none` on 2026-08-21 was launched with
    # `-O training.max_iterations=5000`, while sanity-check mode independently
    # forces the budget to a hardcoded 5000 a few lines below. Both print
    # "Starting training for 5000 iterations", so the log could not answer
    # which one was in effect -- and the answers differ completely (one is the
    # operator's budget for a real run, the other is a single-batch overfit
    # probe that also silences the epoch-validation escape hatch).
    #
    # It deliberately does NOT claim "the user typed this". `main.py` injects
    # overrides of its own and the smoke dispatcher injects
    # `training.max_iterations=<cap>`; all arrive by the same route and are
    # indistinguishable here. The honest claim -- and the one a reader needs --
    # is that the value did not come from the config file.
    budget_source = (
        "-O/--override training.max_iterations"
        if "training.max_iterations" in applied_override_paths(config)
        else "training.max_iterations declared in the config file"
    )

    # Handle infinite/-1 or None
    if max_iterations <= 0:
        # SSOT: config.training.epochs
        epochs = config.training.epochs if config.training.epochs is not None else 100

        loader_len = (
            len(pipeline.data_loaders.get("train")) if pipeline.data_loaders.get("train") else 100
        )
        max_iterations = epochs * loader_len
        # Derived, so neither of the two branches above describes it: the arm
        # declared no usable `max_iterations` and this number is a product of
        # the epoch count and the length of the train loader, which is itself a
        # function of the dataset and batch size. Naming it stops a reader
        # hunting for a `max_iterations:` key that is not there.
        budget_source = f"derived from training.epochs={epochs} x train-loader length {loader_len}"
        logger.info(
            f"[Pipeline] Resolved max_iterations defined by epochs: {epochs} * {loader_len} = {max_iterations}"
        )

    # The budget the ARM declared, captured before sanity mode overwrites it
    # below. The validation-budget warning further down needs it to tell two
    # cases apart that otherwise read identically: a run the MODE made
    # unreachable (the arm is fine, nothing to fix) versus an arm that was
    # already unreachable on the budget it chose (a real defect -- three such
    # arms exist in `experiments/inprogress/`, see #1305). Saying "not a defect
    # in the arm" to the second group would be a false all-clear.
    # `resolve_iteration_budget` is applied below to the override rather than to
    # this value, which is safe because it is the identity for the only
    # reachable scope: `per_rank` only logs, and `global` raises.
    declared_max_iterations = max_iterations

    # 🧪 SANITY CHECK MODE OVERRIDE
    if is_sanity_check:
        # Wrapped, not replaced. The mode's budget is the one in force, but the
        # budget it CLOBBERED is exactly what an operator needs to see -- this
        # override lands after `--override/-O` is applied, so a caller who set
        # `training.max_iterations` watches their value silently vanish. Naming
        # both makes the coincidence of two independent 5000s readable instead
        # of misleading.
        budget_source = (
            f"sanity-check mode (forced; overrides the {max_iterations} from {budget_source})"
        )
        max_iterations = 5000
        logger.info(f"🧪 [SANITY CHECK MODE] Overriding max_iterations to {max_iterations}")
        if logging_service:
            logging_service.log_info(
                f"🧪 SANITY CHECK MODE: Forcing iterations to {max_iterations} to test severe overfitting."
            )

    # Iteration-budget scope. See ``resolve_iteration_budget``: max_iterations
    # is a PER-RANK loop bound, which is why a multi-GPU run was not faster.
    max_iterations = resolve_iteration_budget(max_iterations, config)
    ctx.batch_axes = batch_axes
    ctx.budget_source = budget_source
    ctx.declared_max_iterations = declared_max_iterations
    ctx.max_iterations = max_iterations
