"""Scheduler, EMA and optimizer-mode cadence, and the loop's observers."""

from __future__ import annotations

import logging
from typing import Any

from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.accumulation_owner import policy_owns_accumulation
from spectramr.infrastructure.training.bottleneck_embeddings import embeddings_for
from spectramr.infrastructure.training.gradient_conflict import GradientConflict
from spectramr.infrastructure.training.gradient_norms import GradientNorms
from spectramr.pipelines.training.loop.context import LoopContext

logger = logging.getLogger(__name__)


def _set_optimizer_eval_mode(pipeline: Any, *, train: bool) -> None:
    """Toggle schedule-free optimizers between their gradient and averaged iterates.

    Schedule-free methods (Defazio et al. 2024) maintain an averaged sequence
    distinct from the point the gradient is evaluated at. ``optimizer.eval()``
    swaps the averaged weights in; ``optimizer.train()`` swaps them back.
    Validating without that call measures the wrong point in weight space, and
    the symptom is a metric that looks merely worse rather than a failure --
    which is why this is wired here instead of documented as the user's job.

    Duck-typed on purpose. It must work when the ``[schedulefree]`` extra is
    absent (no class to isinstance against) and for a user-supplied
    implementation. Every ordinary torch optimizer lacks these methods, so this
    is a no-op for them.

    The predicate is ``supports_schedule_free_modes``, not a copy of it. This
    function used to inline its own version that tested only the method for the
    direction being toggled, so an object exposing ``train`` but not ``eval``
    was switched into train mode and never switched back -- two spellings of
    one predicate, already disagreeing (pitfall #13b).
    """
    from spectramr.infrastructure.training.optimizers import (
        supports_schedule_free_modes,
    )

    for optimizer in (getattr(pipeline, "optimizers", None) or {}).values():
        if optimizer is None or not supports_schedule_free_modes(optimizer):
            continue
        getattr(optimizer, "train" if train else "eval")()


def policy_owns_lr_scheduler(strategy: Any) -> bool:
    """Whether the adopted step policy already steps the LR scheduler itself.

    DeepSpeed's ``engine.step()`` steps the scheduler handed to
    ``deepspeed.initialize``; stepping it here too halves the schedule's horizon.
    Read off the executor (``is True``, like the other ownership flags).
    """
    executor = getattr(strategy, "step_executor", None)
    return getattr(executor, "_policy_owns_lr_scheduler", False) is True


def _install_parallel_step_policy(strategy: Any, parallel_runtime: Any) -> None:
    """Hand the parallel strategy's step policy to the strategy's StepExecutor.

    The plugin resolves the policy, the director stores it on
    ``ParallelRuntime`` -- and until this call existed, nothing read it. The
    executor kept the generic ``AMPPolicy``, so ``DeepSpeedStepPolicy``
    (``owns_gradient_accumulation``/``owns_zero_grad``) never took effect: the
    loop ran ``loss.backward()`` + ``optimizer.step()`` instead of
    ``engine.backward()``/``engine.step()``. That is not a crash, it is 1/N^2
    loss scaling with a green test suite.

    The registry allows a CLASS or an INSTANCE. A class is constructed here because
    only this layer knows the clip settings; DeepSpeed hands back a configured
    instance because only the engine knows itself. ``adopt_step_policy`` rejects a
    class outright rather than negotiating capability flags against a descriptor.
    """
    policy = getattr(parallel_runtime, "step_policy", None)
    if policy is None:
        return
    executor = getattr(strategy, "step_executor", None)
    adopt = getattr(executor, "adopt_step_policy", None)
    if not callable(adopt):
        raise RuntimeError(
            "parallel strategy %r supplied a step policy but the resolved "  # noqa: UP031
            "strategy's step_executor cannot adopt it. Refusing to continue: "
            "silently dropping it yields wrong gradients, not an error."
            % (getattr(parallel_runtime, "strategy", "?"),)
        )
    if isinstance(policy, type):
        # Construct with the clip settings the current policy already resolved, so
        # the policy inherits the arm's gradient_clip_value rather than a default.
        current = getattr(executor, "amp_policy", None)
        policy = policy(
            max_grad_norm=getattr(current, "max_grad_norm", 1.0),
            enable_gradient_clipping=getattr(current, "enable_gradient_clipping", True),
        )
    adopt(policy)
    logger.info(
        "[Pipeline] installed %s from parallel strategy %r "
        "(owns_accumulation=%s, owns_zero_grad=%s)",
        type(policy).__name__,
        getattr(parallel_runtime, "strategy", "?"),
        policy_owns_accumulation(policy),
        getattr(policy, "owns_zero_grad", False) is True,
    )


def resolve_scheduler_cadence(strategy: Any, config: Any) -> int:
    """How many iterations pass between LR-scheduler steps.

    Reads ``requested_gradient_accumulation_steps``, **not**
    ``gradient_accumulation_steps``. The distinction is the whole bug:
    ``StepExecutor._negotiate_capabilities`` sets the latter to ``1`` whenever
    the backend owns accumulation itself -- which DeepSpeed does
    (``DeepSpeedStepPolicy.owns_gradient_accumulation = True``). That is correct
    for the *step* path (DeepSpeed accumulates internally, so the executor must
    not accumulate again), but reading it for *cadence* made
    ``_should_step_schedulers`` fire on every iteration instead of every
    ``accumulation_steps``-th.

    With ``accumulation_steps: 2`` the cosine curve therefore ran at double rate
    under DeepSpeed **only**, so the parallel run was not comparable to the
    single-GPU baseline it was supposed to be ranked against -- in a shootout
    whose entire purpose is ranking arms against each other.

    The executor deliberately keeps the configured value under the
    ``requested_`` name so cadence decisions can still see it.
    """
    executor = getattr(strategy, "step_executor", None)
    requested = getattr(executor, "requested_gradient_accumulation_steps", None)
    if requested is not None:
        return max(1, int(requested))
    negotiated = getattr(executor, "gradient_accumulation_steps", None)
    if negotiated is not None:
        return max(1, int(negotiated))
    return max(1, int(config.optimization.gradient.accumulation_steps))


def resolve_ema_warmup_gate(ema: Any, ema_cfg: Any) -> int:
    """How many optimizer steps the loop must SKIP before updating the EMA shadow.

    ``ema.warmup_steps`` means "the length of the EMA warmup period" on both
    EMA paths, but the mechanism differs, so exactly one of the two applies:

    * standard — a hard gate, returned here: no update happens at all, and the
      shadow stays at the random init for that long.
    * adaptive — a soft decay ramp ``initial_decay -> final_decay`` applied
      inside :class:`~spectramr.infrastructure.optimization.ema.ModelEma`, where
      the shadow instead TRACKS the live model from the first update. Stacking
      the hard gate on top would double the warmup period, so this returns 0.

    The decision is taken from the CONSTRUCTED EMA object, not re-derived from
    ``config.ema.enable_adaptive_ema`` (#1294). Until the adaptive ramp was
    implemented, reading the config zeroed ``warmup_steps`` on a promise
    nothing kept, and the knob was silently inert on every adaptive arm; an
    object cannot make a promise it did not keep.

    Args:
        ema: The built EMA tracker, or ``None`` when EMA is disabled.
        ema_cfg: ``config.ema``, or ``None``.

    Returns:
        Optimizer steps to skip before the first EMA update. 0 means "update
        from the first optimizer step".
    """
    if getattr(ema, "adaptive", False):
        return 0
    return getattr(ema_cfg, "warmup_steps", 0) or 0


def open_loop_observers(ctx: LoopContext) -> None:
    config = ctx.config
    output_paths = ctx.output_paths
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    # Initialize training_metrics.csv with all fieldnames upfront.
    # DDP rank-safety: only the main rank writes shared artifacts (CSV / TB /
    # checkpoints / images / final_metrics) to the shared output dir; otherwise
    # every rank races on the same files. ``is_main_rank()`` is True on the
    # single-process path, so non-DDP behavior is unchanged. Validation COMPUTE
    # still runs on all ranks (its metric all-reduce is a collective) — only the
    # side effects are gated.
    is_main_process = RankUtility.is_main_rank()
    # Per-layer gradient share and update ratio on the histogram cadence (main rank only).
    _run_dir = (output_paths or {}).get("run_output_dir")
    grad_norms = (
        GradientNorms(_run_dir, config.logging.intervals.histogram)
        if _run_dir and is_main_process
        else None
    )
    # Loss-term gradient conflict, same cadence; built on every rank so a refusal is uniform
    # (every rank measures, the writer rank writes: config.parallel decides, gradient_conflict_admissibility).
    grad_conflict = GradientConflict.from_config(
        config, _run_dir, strategy, pipeline.models.get("generator")
    )
    # Bottleneck embeddings at validation: an undeclared model refuses here, not at validation.
    embeddings_for(strategy, pipeline, _run_dir)

    # Checkpoints are the ONE shared write that rank-0 gating gets wrong.
    #
    # Under FSDP and DeepSpeed, building the checkpoint is a COLLECTIVE:
    # FSDP's state_dict() all-gathers the shards, and engine.save_checkpoint()
    # synchronises across ranks. Gating those on `is_main_process` means rank 0
    # enters a collective that ranks 1..N never enter, so the job HANGS -- no
    # exception, no log line, just a silent job burning GPU-hours until SLURM
    # kills it at walltime. That is strictly more expensive than a crash.
    #
    # One predicate, derived once, used at every checkpoint site: the adapter
    # decides who *writes*, this decides who *participates*. A future
    # checkpoint call site inherits the answer instead of re-deriving it.
    parallel_runtime = getattr(pipeline, "parallel", None)
    # The step policy is resolved by the plugin but the strategy (and its
    # StepExecutor) is built before the parallel runtime exists, so it has to be
    # installed here -- see _install_parallel_step_policy for what silently
    # breaks without it.
    _install_parallel_step_policy(strategy, parallel_runtime)
    checkpoints_need_all_ranks = bool(
        getattr(parallel_runtime, "checkpoints_require_all_ranks", False)
    )
    may_checkpoint = is_main_process or checkpoints_need_all_ranks
    if checkpoints_need_all_ranks and not is_main_process:
        logger.info(
            "[Pipeline] parallel strategy %r requires collective checkpointing; "
            "this non-zero rank participates in save/load (the adapter decides "
            "which rank writes).",
            getattr(parallel_runtime, "strategy", "?"),
        )
    ctx.grad_conflict = grad_conflict
    ctx.grad_norms = grad_norms
    ctx.is_main_process = is_main_process
    ctx.may_checkpoint = may_checkpoint
    ctx.parallel_runtime = parallel_runtime
