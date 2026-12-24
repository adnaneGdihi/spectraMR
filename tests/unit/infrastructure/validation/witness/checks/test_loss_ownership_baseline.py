"""The undeclared-ownership baseline lives in its own module and is the one the check reads."""

from __future__ import annotations

from spectramr.infrastructure.validation.witness.checks import loss_ownership_checks as loc
from spectramr.infrastructure.validation.witness.checks.loss_ownership_baseline import (
    UNDECLARED_OWNERSHIP_BASELINE,
)


def test_the_check_reads_the_baseline_from_its_new_home():
    assert loc.UNDECLARED_OWNERSHIP_BASELINE is UNDECLARED_OWNERSHIP_BASELINE
    assert "GANTrainingStrategy" in UNDECLARED_OWNERSHIP_BASELINE
    assert all(name.endswith("Strategy") for name in UNDECLARED_OWNERSHIP_BASELINE)
