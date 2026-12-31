"""A network that reads an earlier scan runs under the strategy that supplies one, and only there.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.witness.checks.declared_readout import (
    declared_readout_verdict,
)
from spectramr.infrastructure.validation.witness.checks.undersampling_checks import (
    _resolve_strategy,
)
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["earlier_scan_is_supplied", "supply_defect"]

_CATEGORY = "dead_knob"
_NAME = "earlier_scan_is_supplied"
_CLASS_IDS = ("dead_knob.earlier_scan",)


def supply_defect(settings: Any) -> str | None:
    """Why this arm's network would not get its earlier scan; None when it does or needs none."""
    from spectramr.infrastructure.solver_seats.network_facts import network_class
    from spectramr.infrastructure.training.strategies.earlier_scan import (
        EarlierScanMixin,
        earlier_scan_defect,
    )

    options = getattr(getattr(settings.training, "ssdu", None), "earlier_scan", None)
    strategy = _resolve_strategy(settings)
    supplied = isinstance(strategy, type) and issubclass(strategy, EarlierScanMixin)
    return earlier_scan_defect(network_class(settings), options if supplied else None)


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=_CLASS_IDS,
    severity=Severity.ERROR,
    description="A network that reads an earlier scan gets one, and no other network is handed one",
    fix_hint="Declare training.ssdu.earlier_scan with model_type earlier_scan_unrolled under ssdu.",
)
def earlier_scan_is_supplied(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the network and ``training.ssdu.earlier_scan`` do not match."""
    return declared_readout_verdict(
        _NAME,
        category=_CATEGORY,
        class_ids=_CLASS_IDS,
        defect=supply_defect(subject.settings),
        message="the network and training.ssdu.earlier_scan match",
        yaml_keys=("model.model_type", "training.ssdu.earlier_scan"),
    )
