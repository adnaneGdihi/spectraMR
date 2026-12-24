"""One verdict shape for "a declared knob has a reader" (DECLARE, T1).

Shared by the ``dead_knob`` witnesses that resolve the arm's strategy and ask
whether it reads what the arm declares: nothing declared and a served
declaration pass at INFO; an unserved one is an ERROR naming its keys.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Tier,
    WitnessVerdict,
)

__all__ = ["declared_readout_verdict", "reader_defect"]


def reader_defect(strategy_cls: type | None, refusal: Callable[[Any], str | None]) -> str | None:
    """Why the resolved strategy does not read a declared knob, or None.

    An unresolved strategy is a defect, never a pass; otherwise ``refusal`` asks the class.
    """
    if strategy_cls is None:
        return "the training strategy could not be resolved"
    return refusal(strategy_cls)


def declared_readout_verdict(
    name: str,
    *,
    category: str,
    defect: str | None,
    message: str,
    yaml_keys: Sequence[str] = (),
    class_ids: Sequence[str] = (),
) -> WitnessVerdict:
    """INFO pass with ``message`` when ``defect`` is None, else ERROR with ``defect``."""
    passed = defect is None
    return WitnessVerdict(
        witness_name=name,
        passed=passed,
        message=message if passed else defect,
        severity=Severity.INFO if passed else Severity.ERROR,
        category=category,
        class_ids=tuple(class_ids),
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=() if passed else tuple(yaml_keys),
    )
