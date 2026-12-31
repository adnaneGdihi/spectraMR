"""``data.scanner_twin.heldout_scanners``: scanners no training item, probe item or decision sees.

The training and probe sets are built from :func:`trained_config`, which does not name the held-out
scanners, so nothing drawn or measured for training can depend on one.
"""

from __future__ import annotations

from typing import Any

__all__ = ["check_heldout_scanners", "reported_config", "trained_config"]


def check_heldout_scanners(config: Any) -> None:
    """Raise for a name that is repeated or not configured, and for holding out every scanner."""
    names = config.heldout_scanners
    if len(set(names)) != len(names):
        raise ValueError(f"scanner_twin.heldout_scanners repeats a scanner: {names}")
    if unknown := sorted(set(names) - set(config.scanners)):
        raise ValueError(
            f"scanner_twin.heldout_scanners names {unknown}, which scanners does not configure: "
            f"{sorted(config.scanners)}"
        )
    if len(names) == len(config.scanners):
        raise ValueError(
            "scanner_twin.heldout_scanners holds out every scanner: none is left to train on"
        )


def trained_config(config: Any) -> Any:
    """``config`` without its held-out scanners; ``config`` itself when it holds out none."""
    if not config.heldout_scanners:
        return config
    kept = {k: v for k, v in config.scanners.items() if k not in config.heldout_scanners}
    return config.model_copy(update={"scanners": kept, "heldout_scanners": []})


def reported_config(config: Any) -> Any:
    """``config`` with the held-out scanners last, so the cells of the others keep their numbers."""
    if not config.heldout_scanners:
        return config
    last = {k: config.scanners[k] for k in config.heldout_scanners}
    return config.model_copy(update={"scanners": trained_config(config).scanners | last})
