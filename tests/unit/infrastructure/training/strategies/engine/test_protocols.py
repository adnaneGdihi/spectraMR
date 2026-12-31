from __future__ import annotations

import inspect

from spectramr.infrastructure.training.strategies.engine import DeclaredLossComputer
from spectramr.models.losses.computers import UnifiedReconstructionLossComputer


def test_existing_computer_takes_the_declared_call_shape():
    declared = list(inspect.signature(DeclaredLossComputer.compute).parameters)
    existing = list(inspect.signature(UnifiedReconstructionLossComputer.compute).parameters)

    assert existing == declared
