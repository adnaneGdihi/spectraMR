"""``data.scanner_twin.item_mix``: batches of a second item kind beside those of ``item``."""

from __future__ import annotations

from typing import Any

__all__ = ["BESIDE", "check_item_mix"]

#: ``item`` to the kinds whose batches the strategy that reads ``item`` can also read. A session
#: beside stacks is a stack whose neighbour slices were not acquired: the mapping network reads
#: them as it reads an absent contrast, zero.
BESIDE: dict[str, tuple[str, ...]] = {"stack": ("session",)}


def check_item_mix(config: Any) -> None:
    """Refuse, by name, kinds whose batches one strategy cannot read in turn."""
    if (mix := config.item_mix) is None:
        return
    allowed = BESIDE.get(config.item, ())
    if not mix or (unread := sorted(set(mix) - set(allowed))):
        named = ", ".join(f"{k} with {', '.join(v)}" for k, v in BESIDE.items())
        raise ValueError(
            f"scanner_twin.item_mix {sorted(mix)} beside item: {config.item} is not readable: the "
            f"batches one run can mix are item: {named}"
            + ("" if not mix else f"; a {config.item} run cannot read {', '.join(unread)} batches")
        )
    if not all(0.0 < share < 1.0 for share in mix.values()):
        raise ValueError(f"scanner_twin.item_mix shares must lie between 0 and 1, got {mix}")
