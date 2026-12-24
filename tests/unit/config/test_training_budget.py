"""``zero_budget_defect``: the one budget rule the validator and the witness share."""

from __future__ import annotations

from spectramr.config.training_budget import zero_budget_defect


def test_zero_epochs_with_no_iterations_is_the_finding() -> None:
    """Planted violation."""
    message = zero_budget_defect({"epochs": 0}, trains_nothing=False)
    assert message is not None and "training.epochs=0" in message


def test_a_positive_iteration_budget_rescues_zero_epochs() -> None:
    assert zero_budget_defect({"epochs": 0, "max_iterations": 100000}, trains_nothing=False) is None


def test_a_strategy_that_trains_nothing_is_exempt() -> None:
    """The exemption is the caller's class-level answer, not a spelling of the block."""
    assert zero_budget_defect({"epochs": 0, "max_iterations": 0}, trains_nothing=True) is None
    # The mode token alone no longer exempts anything: only the resolved class does.
    assert (
        zero_budget_defect({"epochs": 0, "training_mode": "calibration"}, trains_nothing=False)
        is not None
    )


def test_a_missing_epochs_key_is_not_a_zero_budget() -> None:
    assert zero_budget_defect({}, trains_nothing=False) is None
    assert zero_budget_defect(None, trains_nothing=False) is None


def test_a_boolean_or_prose_value_is_not_a_number() -> None:
    assert zero_budget_defect({"epochs": True}, trains_nothing=False) is None
    assert zero_budget_defect({"epochs": "many"}, trains_nothing=False) is None
