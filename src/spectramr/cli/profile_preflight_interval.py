"""Refuse a profiling run whose validation gate can never fire.

Split from :mod:`spectramr.cli.profile_preflight`, which owns the other checks
and the entry point that runs them all.
"""

from __future__ import annotations

from typing import Any

#: Targets whose iteration budget is the one the config declares.
#:
#: ``sanity_check`` is deliberately ABSENT. That mode OVERWRITES
#: ``training.max_iterations`` with 5000 *after* overrides are applied
#: (``pipelines/training_loop.py`` ~line 774), so the two numbers this check
#: would compare are not the two numbers the loop ends up using: an arm with a
#: consistent 15000/15000 pair is made inconsistent BY THE MODE. The loop makes
#: exactly this exemption — it warns for a sanity check and raises only for a
#: real train — and this set is how that exemption is honoured here.
INTERVAL_TARGETS = frozenset({"train"})


def check_validation_interval(*, settings: Any, target: str) -> None:
    """Refuse a budget the validation gate can never fire inside.

    Reproduces the loop's own verdict by calling the loop's own predicate, and
    only where that verdict is *knowable* up front. Three things make it
    unknowable, and each returns instead of guessing:

    * ``training.max_iterations`` is ``None`` — the budget is then derived at
      runtime from ``epochs x len(train_loader)``, and the loader does not exist
      yet;
    * ``validation.schedule.on_epoch`` is on — the epoch gate can rescue the
      run, but whether it does depends on ``len(train_loader)``, same problem;
    * ``target`` is ``sanity_check`` — see :data:`INTERVAL_TARGETS`.

    An arm declaring ``validation.enabled: false`` passes: the data builder attaches no val
    loader, so the loop never applies the gate (issue #673).

    The one residual imprecision is stated rather than hidden: the loop also
    requires a validation loader to exist before it raises, and that too needs a
    built pipeline. An arm with no validation split would therefore be refused
    here and would have run there — so the message names the override that
    resolves it either way rather than telling the operator to edit the arm.
    """
    if target not in INTERVAL_TARGETS:
        return
    from spectramr.config.schemas.validation import validation_declared_off

    training = getattr(settings, "training", None)
    validation = getattr(settings, "validation", None)
    if validation_declared_off(validation):
        return
    schedule = getattr(validation, "schedule", None)
    max_iterations = getattr(training, "max_iterations", None)
    eval_interval = getattr(schedule, "interval_steps", None)
    if not isinstance(max_iterations, int) or max_iterations <= 0:
        return
    if not isinstance(eval_interval, int):
        return
    if getattr(schedule, "on_epoch", False):
        return

    from spectramr.pipelines.training.gates import validation_can_fire

    # `eval_on_epoch=False` is not a restatement of the branch above -- it is
    # what makes this call answer the STEP gate alone, the only half of
    # `validation_can_fire` that is decidable without a built train loader.
    if validation_can_fire(
        eval_interval=eval_interval,
        max_iterations=max_iterations,
        eval_on_epoch=False,
    ):
        return

    suggested = max(1, max_iterations // 2)
    raise ValueError(
        f"validation.schedule.interval_steps={eval_interval} exceeds this run's "
        f"whole budget of {max_iterations} iterations, so the validation gate "
        f"can NEVER fire: the profiled run would train to completion, evaluate "
        f"early stopping zero times, write no best checkpoint, and the loop "
        f"would raise ConfigurationError after the environment is built.\n"
        f"  Fix: pass `-O validation.schedule.interval_steps={suggested}` "
        f"(>= 2 events) alongside the budget you already set. "
        f"`-O validation.schedule.on_epoch=true` is the other route, but it is "
        f"a weaker one: the epoch gate only fires if a whole epoch fits inside "
        f"the budget, and this check goes silent once on_epoch is set because "
        f"the train loader's length is not knowable here.\n"
        f"  Refused here rather than at runtime because the environment build "
        f"costs minutes and Scalene would still write a profile of it."
    )


__all__ = ["INTERVAL_TARGETS", "check_validation_interval"]
