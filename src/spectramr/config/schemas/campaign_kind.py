"""Rules of a campaign arm's ``kind`` that need the whole campaign (SPEC-LIFECYCLE-001 X3)."""

from collections.abc import Callable, Iterable
from typing import Any

from spectramr.config.schemas.enums import ConfigKind


def refuse_illegal_operations(
    execution: str, arms: Iterable[Any], overrides_for: Callable[[Any], dict[str, Any]]
) -> None:
    """Raise ``ValueError`` for an operation arm outside a sequential campaign or with config overrides.

    Only the sequential submitter emits the ``checkpoint-op run`` verb, and that verb takes no
    ``-O``. Host-side, once per campaign load.
    """
    ops = [a for a in arms if a.kind == ConfigKind.OPERATION]
    if ops and execution != "sequential":
        raise ValueError(
            f"kind: operation runs only in execution: sequential, but execution is "
            f"{execution!r} and {[a.name for a in ops]} declare it."
        )
    if overridden := [a.name for a in ops if overrides_for(a)]:
        raise ValueError(f"{overridden} are operations, which take no config_overrides.")
