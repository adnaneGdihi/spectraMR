"""One owner for "does this arm declare a training budget" (cohort review 2026-09-02).

``ConfigValidator`` (the train-time gate, ``[epochs_valid]``) and the
``training_budget_is_positive`` witness (the audit) both read this rule. Whether
the arm optimises nothing is a property of its strategy class
(``trains_nothing``), which ``config/`` cannot resolve, so each caller passes it in.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["zero_budget_defect"]


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def zero_budget_defect(
    training: Mapping[str, object] | None, *, trains_nothing: bool
) -> str | None:
    """The finding, or None: ``epochs`` at or below zero with no positive ``max_iterations``.

    Reads the raw ``training`` block (a mapping), so the validator's dict view and
    the witness's raw YAML see the same rule. A missing ``epochs`` is the schema
    default's business, not a zero budget; a strategy that ``trains_nothing`` is
    exempt, since ``epochs: 0`` is its contract.
    """
    if trains_nothing:
        return None
    training = training or {}
    epochs = _number(training.get("epochs"))
    max_iter = _number(training.get("max_iterations"))
    if epochs is not None and epochs <= 0 and (max_iter is None or max_iter <= 0):
        return (
            f"training.epochs={int(epochs)} and no positive training.max_iterations: a "
            "budget of zero steps trains nothing and still writes a run directory."
        )
    return None
