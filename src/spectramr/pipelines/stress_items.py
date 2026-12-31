"""Which ``data.scanner_twin.item`` kinds ``stress-test`` scores, what a level leaves of their target,
and which settings of a level reach the arm at all."""

from __future__ import annotations

from typing import Any

from pydantic import TypeAdapter

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_heldout import trained_config
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_OPTIONS
from spectramr.config.schemas.data.scanner_twin_task import degradations

__all__ = ["item_refused", "unread_of", "with_target_of"]

#: The kinds whose items a reconstruction network is scored on as they are.
_SCORED = ("scan", "series", "saturation", "phase_contrast")
#: The kinds without a target unless ``corrects`` names what it lacks.
_NAMED_TARGET = ("series", "saturation")


def item_refused(arm: Any) -> str | None:
    """Why the items of the simulator arm ``arm`` are not scored; None when they are."""
    item = arm.data.scanner_twin.item
    if item in _SCORED or (item == "session" and arm.training.multi_parameter is not None):
        return None
    return (
        f"its items are {item!r}: stress-test scores the items {', '.join(_SCORED)}, or the "
        "maps of a multi-parameter network from a session"
    )


def _of_other_anatomies(change: dict[str, Any], own: set[str], path: str) -> list[str]:
    if change and set(change) <= set(ANATOMIES):
        return [] if own & set(change) else [f"{path}.{name}" for name in sorted(change)]
    inner = [(f"{path}.{k}", v) for k, v in change.items() if isinstance(v, dict)]
    return [found for at, v in inner for found in _of_other_anatomies(v, own, at)]


def unread_of(change: dict[str, Any], anatomies: set[str], protocols: set[str]) -> list[str]:
    """The settings of one level that an arm of ``anatomies`` scanned by ``protocols`` never reads.

    A setting given for several anatomies or protocols serves several arms, and is read when it
    names one of this arm's.
    """
    found = _of_other_anatomies(change.get("scanner") or {}, anatomies, "scanner")
    named = set(change.get("protocols") or {})
    if named and not named & protocols:
        found += [f"protocols.{name}" for name in sorted(named)]
    return found


def _present(config: Any, scanner: Any) -> list[str]:
    found = degradations(config, scanner)
    return [*found["input_only"], *found["input_and_target"]]


def _corrected(trained: Any, twin: dict[str, Any]) -> list[str]:
    """What the target of a condition lacks: what the arm's target lacked, and every error that no
    scanner it trained on had."""
    fields = type(trained).model_fields
    typed = {
        name: TypeAdapter(fields[name].annotation).validate_python(twin[name])
        for name in ("scanners", "protocols")
    }
    condition = trained.model_copy(update=typed)
    known = {name for row in trained.scanners.values() for name in _present(trained, row)}
    [scanner] = condition.scanners.values()
    here = _present(condition, scanner)
    found = [name for name in trained.corrects if name in here]
    found += [name for name in here if name not in known]
    if not found:
        raise ValueError(
            f"stress-test: the arm corrects {trained.corrects} and the condition has none of them "
            f"(it has {here}), so its input would be its target"
        )
    return found


def with_target_of(config: ScannerTwinConfigSchema | None, twin: dict[str, Any]) -> dict[str, Any]:
    """The block ``twin`` of one condition with the target its arm trained for.

    ``config`` is the arm's own block; None for a measured-data arm, which is fed single scans.
    """
    item, twin = twin.get("item", "scan"), dict(twin)
    # The levels add errors on purpose, so what the arm corrected no longer lists them all.
    twin.pop("corrects", None)
    if config is not None and item in _NAMED_TARGET:
        twin["corrects"] = _corrected(trained_config(config), twin)
    if item in ITEM_OPTIONS["hidden_lesions"].kinds:
        twin["hidden_lesions"] = "report"  # a worse scan may hide what the nominal one shows
    return twin
