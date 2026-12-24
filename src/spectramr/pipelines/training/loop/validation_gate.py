"""Whether validation can fire at all on this budget and loaders."""

from __future__ import annotations

import logging

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategy_factory import trains_nothing
from spectramr.pipelines.training.gates import epoch_validation_can_fire, validation_can_fire
from spectramr.pipelines.training.loop.context import LoopContext
from spectramr.pipelines.validation_evidence import ValidationTally

logger = logging.getLogger(__name__)


def check_validation_gate(ctx: LoopContext) -> None:
    _has_train_loader = ctx._has_train_loader
    config = ctx.config
    declared_max_iterations = ctx.declared_max_iterations
    eval_interval = ctx.eval_interval
    eval_interval_epochs = ctx.eval_interval_epochs
    eval_on_epoch = ctx.eval_on_epoch
    is_sanity_check = ctx.is_sanity_check
    max_iterations = ctx.max_iterations
    pipeline = ctx.pipeline
    train_loader_len = ctx.train_loader_len
    # The THIRD interval-vs-budget gate, and the only one that was never
    # checked. Its two siblings above (`logging.intervals.log`,
    # `metrics.train_metric_interval`) each get a budget warning AND an
    # unconditional first/last-iteration force. `validation.schedule.
    # interval_steps` has neither: its gate in the loop is a bare
    # `iteration % eval_interval == 0`. So the one interval whose absence is
    # most expensive is the one with no protection at all.
    #
    # This is checked HERE rather than beside its siblings because
    # it needs the loaders: `max_iterations` can be epoch-derived at runtime
    # and both gates depend on the val loader's existence and the
    # train loader's length. A Pydantic cross-field validator cannot see any
    # of that, which is why this is a runtime guard and not a schema rule.
    #
    # FATAL, matching the #178 monitor ruling rather than the WARNING its
    # siblings get. Zero validation events costs BOTH mechanisms at once --
    # early stopping never evaluates and the best checkpoint is never written
    # -- and the run still exits 0 reporting success. #178 already called that
    # exact consequence pair fatal; the only difference here is that the
    # RuntimeError it installed lives INSIDE a validation event, so zero events
    # makes the guard itself unreachable (pitfall #16: a mechanism that reads
    # as protection but cannot fire).
    _val_loader_present = bool(pipeline.data_loaders.get("val"))
    # Whether validation measured anything at all (#181); judged at the return.
    validation_tally = ValidationTally()
    _can_fire = validation_can_fire(
        eval_interval=eval_interval,
        max_iterations=max_iterations,
        # Sanity checks obey `eval_interval` strictly (see the validation gate),
        # so the epoch escape hatch does not exist in that mode.
        eval_on_epoch=eval_on_epoch and not is_sanity_check,
        eval_interval_epochs=eval_interval_epochs,
        train_loader_len=train_loader_len,
        has_train_loader=_has_train_loader,
    )
    _epoch_gate_reaches = epoch_validation_can_fire(
        max_iterations=max_iterations,
        eval_on_epoch=eval_on_epoch and not is_sanity_check,
        eval_interval_epochs=eval_interval_epochs,
        train_loader_len=train_loader_len,
        has_train_loader=_has_train_loader,
    )

    # `not is_sanity_check` is load-bearing, and is the one exemption this
    # guard makes. Sanity-check mode OVERWRITES `max_iterations` with 5000 at
    # startup -- after any `--override/-O` override has been applied -- so an arm
    # declaring a perfectly consistent `max_iterations: 15000` /
    # `interval_steps: 15000` pair is made inconsistent BY THE MODE, over a
    # budget it never chose and cannot override. Raising there would block a
    # sanity check on 57 of the 647 `experiments/inprogress/` arms (measured
    # 2026-08-21) and the only way out would be editing the YAML. So sanity
    # mode gets the diagnosis without the veto: warn, attribute the budget to
    # the mode, and let the check run.
    # A certify-only mode takes no step and validates nothing in the loop: its val
    # loader is the calibration cohort the post-loop hook consumes, so a zero budget
    # is its contract rather than an unreachable gate (#1374).
    _gate_unreachable = _val_loader_present and not _can_fire and not trains_nothing(config)
    if _gate_unreachable and not is_sanity_check:
        raise ConfigurationError(
            f"validation.schedule.interval_steps={eval_interval} exceeds this "
            f"run's whole budget of {max_iterations} iterations, so the "
            f"validation gate can NEVER fire: this run would train to "
            f"completion, evaluate early stopping zero times, write no "
            f"best checkpoint, and still exit reporting success. "
            f"Set validation.schedule.interval_steps to at most "
            f"{max(1, max_iterations // 2)} (>= 2 events), or enable "
            f"validation.schedule.on_epoch with a train loader of "
            f"{train_loader_len} step(s) per epoch. If you shortened the run "
            f"with `-O training.max_iterations={max_iterations}`, pass "
            f"`-O validation.schedule.interval_steps="
            f"{max(1, max_iterations // 2)}` alongside it to match."
        )

    # Same unreachable gate, but the budget is the MODE's -- see above. Still
    # reported, because a sanity check that silently skips validation is a
    # sanity check that cannot catch a val-time defect, and the whole point of
    # running one is to find defects cheaply.
    #
    # Two different findings share this branch, and they must not share a
    # message. If the interval also exceeds the budget the ARM declared, the
    # mode is not the cause: the arm would skip validation just as completely on
    # a full-length run, and it is the raise above that it will meet the moment
    # it runs outside sanity mode. Telling that operator "not a defect in the
    # arm" would be a false all-clear on the one occasion the mode surfaced a
    # real defect early -- so the attribution is conditioned, not asserted.
    elif _gate_unreachable:
        _arm_survives_own_budget = validation_can_fire(
            eval_interval=eval_interval,
            max_iterations=declared_max_iterations,
            eval_on_epoch=eval_on_epoch,
            eval_interval_epochs=eval_interval_epochs,
            train_loader_len=train_loader_len,
            has_train_loader=_has_train_loader,
        )
        if _arm_survives_own_budget:
            logger.warning(
                "[Pipeline] SANITY CHECK MODE compressed this run's budget to %d "
                "iterations, below this arm's validation.schedule.interval_steps="
                "%d, so validation will NOT run at all during this check -- it "
                "exercises the training path only. This is the mode's budget, not "
                "a defect in the arm: on its declared budget of %d, validation "
                "does fire. Override validation.schedule.interval_steps to at "
                "most %d to exercise the validation path too.",
                max_iterations,
                eval_interval,
                declared_max_iterations,
                max(1, max_iterations // 2),
            )
        else:
            logger.warning(
                "[Pipeline] validation.schedule.interval_steps=%d exceeds this "
                "arm's OWN declared budget of %d iterations, so validation can "
                "never fire -- on this sanity check (budget compressed to %d by "
                "the mode) and equally on a full-length run. This is a defect in "
                "the arm, not an artefact of sanity mode, and it is fatal outside "
                "this mode. Set validation.schedule.interval_steps to at most %d, "
                "or enable validation.schedule.on_epoch.",
                eval_interval,
                declared_max_iterations,
                max_iterations,
                max(1, declared_max_iterations // 2),
            )

    # The degenerate-but-legal case: exactly ONE validation event, landing on
    # the final iteration. Not fatal -- the arm does validate, and a run
    # deliberately validating once at the end is a legitimate choice -- but it
    # voids the cost argument the #178 guard states verbatim ("This fires on
    # the FIRST validation event, so the cost of a typo'd monitor is one
    # validation pass rather than the whole budget"). With the only event on
    # the last iteration, ANY validation-time failure -- an unresolvable
    # monitor, a mask-schedule contract violation, a val-time OOM -- costs the
    # entire budget before it is discovered. Observed on
    # `experiment_11_attention_none` overridden to `max_iterations=5000` with
    # the arm's declared `interval_steps: 5000`: 5 h 17 m on 4 GPUs, no best
    # checkpoint, and the failure was deterministic and weight-independent.
    #
    # Gated on `config.validation` being declared: `eval_interval` FALLS BACK
    # to `max_iterations` when the block is absent, and warning about a
    # value the user never wrote would be noise on every validation-less arm.
    #
    # WARNING rather than INFO for the same reason as its two siblings:
    # `LoggingService.setup` clamps every logger AND handler to
    # `logging.sinks.level`, so an INFO is discarded on the arms that need it.
    elif (
        _val_loader_present
        and config.validation is not None
        and eval_interval == max_iterations
        # `max_iterations == 1` is the fixed point where this advice eats
        # itself: the recommended `max_iterations // 2` floors to 1, which is
        # the value already set, so the warning would tell the user to write
        # what they already wrote. A 1-iteration arm validating on iteration 1
        # is also not degenerate -- it is the only schedule available. 13 of
        # the 647 `inprogress/` arms are exactly this shape (measured
        # 2026-08-21), all deliberate 1-step eval arms.
        and max_iterations > 1
        and not _epoch_gate_reaches
    ):
        logger.warning(
            "[Pipeline] validation.schedule.interval_steps=%d equals this run's "
            "whole budget, so validation runs exactly ONCE, on the final "
            "iteration %d. Early stopping can never act on it and any "
            "validation-time failure costs the entire budget before it is "
            "seen. Set validation.schedule.interval_steps to at most %d to get "
            "an early event that fails fast.",
            eval_interval,
            max_iterations,
            max(1, max_iterations // 2),
        )
    ctx.validation_tally = validation_tally
