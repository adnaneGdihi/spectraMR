"""Pure decisions about when the training loop fires validation, EMA updates and scheduler steps."""

from typing import Any

from spectramr.infrastructure.training.accumulation_owner import is_accumulation_boundary


def _resync_scheduler_base_lrs(sched: Any) -> None:
    """Extend an LR scheduler's per-group lists to match its optimizer's current
    ``param_groups`` before ``scheduler.step()``.

    PyTorch LR schedulers snapshot ``base_lrs`` (one entry per param group) at
    construction. ~25 strategies register extra trainable params on the base
    loop's ``opt_g`` / ``opt_d`` via ``add_param_group()`` *after* the scheduler
    is built (TTO, IB-VF, Cycle-Bloch, LOUPE, PILOT, …); the next ``step()`` then
    zips mismatched lengths and raises ``zip() argument 2 is longer than
    argument 1`` (smoke audit 2026-06-03, F7d — exp_vf_tto_v2). This is the
    single universal backstop at the step site: idempotent (appends only the
    shortfall), and it also covers a :class:`WarmupScheduler`'s own
    ``base_lrs`` / ``warmup_start_lr`` / ``warmup_end_lr`` plus its wrapped
    ``main_scheduler``. New groups' base LR is read from ``initial_lr`` (set by
    ``add_param_group(lr=...)``), falling back to the live ``lr``.
    """
    main = getattr(sched, "main_scheduler", None)
    opt = getattr(sched, "optimizer", None) or getattr(main, "optimizer", None)
    if opt is None:
        return
    n_groups = len(opt.param_groups)
    seen: set[int] = set()
    for obj in (sched, main):
        if obj is None:
            continue
        for attr in ("base_lrs", "warmup_start_lr", "warmup_end_lr"):
            seq = getattr(obj, attr, None)
            if isinstance(seq, list) and id(seq) not in seen and len(seq) < n_groups:
                seen.add(id(seq))
                seq.extend(
                    g.get("initial_lr", g.get("lr", 0.0)) for g in opt.param_groups[len(seq) :]
                )


def _is_epoch_boundary(iteration: int, train_loader_len: int, has_train_loader: bool) -> bool:
    """Whether ``iteration`` lands on a training-epoch boundary.

    True only when a non-empty train loader exists AND the iteration is a
    multiple of its length. The ``has_train_loader`` guard is load-bearing:
    ``train_loader_len`` falls back to ``1`` when the loader is missing/empty,
    and ``iteration % 1 == 0`` is always True — so without the guard a
    missing/empty loader would be treated as a *perpetual* epoch boundary
    (triggering epoch-based validation every step). This preserves the original
    inline semantics after the PIPE-1 hoist
    (backlog_wasted_compute_audit_2026_05_29).
    """
    return has_train_loader and (iteration % train_loader_len == 0)


def validation_can_fire(
    *,
    eval_interval: int,
    max_iterations: int,
    eval_on_epoch: bool = False,
    eval_interval_epochs: int = 1,
    train_loader_len: int = 1,
    has_train_loader: bool = False,
) -> bool:
    """Whether ANY validation event is reachable inside this run's budget.

    The loop iterates ``range(first_iteration, max_iterations + 1)`` and fires
    validation from two additive gates (``TrainingLoop.run``): the step gate
    ``iteration % eval_interval == 0`` and, when ``eval_on_epoch``, the epoch
    gate ``_is_epoch_boundary(...) and epoch % eval_interval_epochs == 0``.
    Neither gate is forced on the first or last iteration -- unlike the logging
    and train-metric gates, which are. So an ``eval_interval`` above the budget
    yields *zero* validation events, and the loop has no way to notice.

    That silence is expensive rather than merely untidy: validation is what
    feeds early stopping and the best checkpoint. With no event, neither
    mechanism ever runs, the unresolvable-monitor ``RuntimeError`` that is
    supposed to cap the cost of a typo'd monitor at one validation pass is
    unreachable (it lives *inside* an event), and the run still exits 0
    reporting success. That is the exact consequence pair #178 ruled FATAL.

    Reachability, gate by gate:

    * **Step gate.** Iterations run 1..``max_iterations`` and the schema pins
      ``interval_steps >= 1``, so the earliest event is at ``eval_interval``
      itself. It is reachable iff ``0 < eval_interval <= max_iterations`` --
      independently of ``first_iteration``, since a resumed run can only lose
      the events it already ran.
    * **Epoch gate.** Boundaries land at ``k * train_loader_len``, where the
      loop's own ``epoch = iteration // train_loader_len`` makes the epoch
      index exactly ``k``. The smallest ``k >= 1`` satisfying
      ``k % eval_interval_epochs == 0`` is ``eval_interval_epochs``, so the
      first epoch-gated event sits at ``eval_interval_epochs *
      train_loader_len``. ``has_train_loader`` is load-bearing for the same
      reason it is in :func:`_is_epoch_boundary`.

    The caller owns the two conditions that are not arithmetic: a validation
    loader must exist, and sanity-check mode disables the epoch gate.
    """
    step_gate_fires = 0 < eval_interval <= max_iterations
    return step_gate_fires or epoch_validation_can_fire(
        max_iterations=max_iterations,
        eval_on_epoch=eval_on_epoch,
        eval_interval_epochs=eval_interval_epochs,
        train_loader_len=train_loader_len,
        has_train_loader=has_train_loader,
    )


def epoch_validation_can_fire(
    *,
    max_iterations: int,
    eval_on_epoch: bool,
    eval_interval_epochs: int = 1,
    train_loader_len: int = 1,
    has_train_loader: bool = False,
) -> bool:
    """Whether the epoch-boundary validation gate reaches a single event.

    Split out of :func:`validation_can_fire` because the caller needs the two
    gates separately: the step gate's *degenerate* case (exactly one event, on
    the final iteration) is only worth warning about when the epoch gate is not
    quietly supplying earlier ones.
    """
    return (
        eval_on_epoch
        and has_train_loader
        and train_loader_len > 0
        and max(1, eval_interval_epochs) * train_loader_len <= max_iterations
    )


def ema_should_update(
    iteration: int,
    update_frequency: int,
    warmup_steps: int = 0,
    gradient_accumulation_steps: int = 1,
) -> bool:
    """Whether to apply the EMA shadow-weight update after micro-batch ``iteration``.

    The shadow tracks the weights, which change only at an optimizer step, so
    the update fires on the accumulation boundary ``iteration % gas == 0`` (1-based)
    and both knobs count optimizer steps:

    * ``ema.update_frequency`` — update on every ``update_frequency``-th
      optimizer step (non-positive/missing → 1, i.e. every step);
    * ``ema.warmup_steps`` — skip updates for the first ``warmup_steps``
      optimizer steps (the shadow holds its init value until then).

    Gating on the micro-batch instead blended the shadow ``gas`` times per
    optimizer step, ``gas - 1`` of them onto unchanged weights, so the effective
    decay was ``decay**gas`` on the 163 inprogress arms with accumulation.

    NOTE: the adaptive-EMA path consumes ``warmup_steps`` internally, so callers
    must pass ``warmup_steps=0`` there to avoid double-counting.
    """
    gas = max(1, int(gradient_accumulation_steps))
    if not is_accumulation_boundary(iteration, gas):
        return False
    step = iteration // gas
    if warmup_steps and step < warmup_steps:
        return False
    freq = update_frequency if (update_frequency and update_frequency > 0) else 1
    return step % freq == 0


def _should_step_schedulers(
    iteration: int, start_iteration: int, gradient_accumulation_steps: int
) -> bool:
    """Whether per-iteration LR schedulers should step this iteration.

    Schedulers must advance on the optimizer cadence — once per
    ``gradient_accumulation_steps`` micro-batches — not on every iteration;
    otherwise the schedule decays N times too fast under accumulation. The first two
    iterations are skipped to avoid PyTorch's "step before optimizer.step()"
    warning. The optimizer boundary mirrors the trainer:
    ``(iteration + 1) % gas == 0``.
    """
    if iteration <= start_iteration + 1:
        return False
    gas = max(1, int(gradient_accumulation_steps))
    return is_accumulation_boundary(iteration, gas)
