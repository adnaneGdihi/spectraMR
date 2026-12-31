"""A course network and a scan-choosing policy each read one item kind of ``data.scanner_twin``.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_treatments import TREATMENTS
from spectramr.infrastructure.validation.witness.checks.declared_readout import (
    declared_readout_verdict,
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

__all__ = ["item_defect", "twin_item_is_read"]

_CATEGORY = "dead_knob"
_NAME = "twin_item_is_read"
_CLASS_IDS = ("dead_knob.twin_item_unread",)
_KEYS = ("data.scanner_twin.item",)


def _treatment_defect(twin: Any, kwargs: dict[str, Any]) -> str | None:
    """The network tells apart ``num_treatments`` values of the batch key ``treatment``."""
    if twin.course is None or not (count := kwargs.get("num_treatments")):
        return None
    if unknown := [name for name in twin.course.treatments if TREATMENTS.index(name) >= count]:
        return (
            f"data.scanner_twin.course.treatments {unknown} need model_kwargs.num_treatments: "
            f"{len(TREATMENTS)}, got {count}"
        )
    return None


def item_defect(settings: Any) -> str | None:
    """Which reader the item kind does not serve; None when each gets its own."""
    cfg = getattr(settings.training, "multi_parameter", None)
    if getattr(settings.data, "dataset_type", None) != "scanner_twin" or cfg is None:
        return None
    twin = settings.data.scanner_twin
    kwargs = getattr(settings.model, "model_kwargs", None) or {}
    if kwargs.get("num_treatments"):
        reader, needs = "a course network (model_kwargs.num_treatments)", "course"
    elif getattr(cfg, "scan_agent", None) is not None:
        reader, needs = "training.multi_parameter.scan_agent", "session"
    else:
        return None
    if twin.item == needs:
        return _treatment_defect(twin, kwargs)
    return f"{reader} needs data.scanner_twin.item: {needs}, got {twin.item!r}"


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=_CLASS_IDS,
    severity=Severity.ERROR,
    description="A course network gets item: course and a scan agent item: session",
    fix_hint="Set data.scanner_twin.item to the kind the message names.",
)
def twin_item_is_read(subject: WitnessSubject) -> WitnessVerdict:
    """Error on an item kind that the network or the policy does not read."""
    return declared_readout_verdict(
        _NAME,
        category=_CATEGORY,
        class_ids=_CLASS_IDS,
        defect=item_defect(subject.settings),
        message="the simulated item is the one the network or policy reads",
        yaml_keys=_KEYS,
    )
