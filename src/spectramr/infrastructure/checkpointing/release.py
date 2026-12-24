"""The one resolver of which part of a checkpoint is "the model" (SPEC-LIFECYCLE-001 C1).

A consolidation operation records its choice in ``manifest.lifecycle.released_part``; a file
without one keeps the legacy default. The three readers that disagree today (inference prefers
``ema``, transfer-init always reads ``generator``, validation always swaps the shadow in) are
pointed here one PR at a time; this module is imported explicitly, never by the package ``__init__``.
"""

from collections.abc import Collection, Mapping
from typing import Any, Literal

#: Where the answer came from, stamped next to the chosen part.
ReleasePartSource = Literal["consolidated", "override", "legacy_default"]


#: The parts a checkpoint can release as "the model".
RELEASABLE: tuple[str, ...] = ("generator", "ema")


def _checked(part: str, parts: Collection[str], why: str) -> str:
    if part not in RELEASABLE:
        raise ValueError(f"{why} names part {part!r}; releasable parts are {list(RELEASABLE)}")
    if part == "ema" and "ema" not in parts:
        raise ValueError(f"{why} names part 'ema' but the checkpoint holds {sorted(parts)}")
    return part


def released_part(
    meta: Mapping[str, Any],
    parts: Collection[str],
    *,
    use_ema_override: bool | None,
) -> tuple[str, ReleasePartSource]:
    """Return the part to release and why: ``meta["manifest"]["lifecycle"]["released_part"]``
    (``consolidated``), an explicit ``use_ema`` (``override``), or ``ema`` when present else
    ``generator`` for a file with no record (``legacy_default``).

    Raises on an unknown part, and when an override contradicts a recorded consolidation.
    Host-side, once per load.
    """
    recorded = ((meta.get("manifest") or {}).get("lifecycle") or {}).get("released_part")
    override = None if use_ema_override is None else ("ema" if use_ema_override else "generator")
    if recorded is not None:
        part = _checked(recorded, parts, "manifest.lifecycle.released_part")
        if override is not None and override != part:
            raise ValueError(
                f"use_ema asks for {override!r} but the checkpoint's consolidation released {part!r}"
            )
        return part, "consolidated"
    if override is not None:
        return _checked(override, parts, "use_ema"), "override"
    return ("ema" if "ema" in parts else "generator"), "legacy_default"
