"""What a declared ``target_scanner`` refuses of the chain around it (``DECLARED_CHECKS``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["check_target_scanner"]


def check_target_scanner(kwargs: Mapping[str, Any], config: Any) -> None:
    """Refuse a chain whose work the step would discard, or whose measurement contradicts it."""
    refused = {
        "undersampling (the input is made from the target, not from the masked scan)": (
            config.acceleration != 1 or config.image_undersampling
        ),
        "physics.digital_twin (it would degrade an input this step replaces)": (
            config.digital_twin_apply
        ),
        "data consistency (the k-space of the batch is the source scanner's)": (
            config.reads_measurement
        ),
        "another transform declared before it (its input would be replaced)": (
            config.extra_transforms[0][0] != "target_scanner"
        ),
        "a second target_scanner": (
            sum(name == "target_scanner" for name, _ in config.extra_transforms) > 1
        ),
    }
    if found := [why for why, holds in refused.items() if holds]:
        raise ValueError(f"target_scanner does not run with {'; '.join(found)}")
