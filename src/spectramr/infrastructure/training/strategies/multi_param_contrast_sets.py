"""Sessions that hold different contrasts (``data.scanner_twin.contrast_sets``): which the batch holds
(``contrast_present``), and what the mapping strategy refuses beside them."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_contrast_sets import (
    ScannerTwinContrastSetsSchema,
)
from spectramr.data.batch_types import read_batch_field

__all__ = ["check_contrast_sets", "contrast_present"]


def check_contrast_sets(network: Any, cfg: Any, data: Any) -> None:
    """An absent contrast has no image, k-space or reference: refuse what would read it as one."""
    twin = getattr(data, "scanner_twin", None)
    if not isinstance(getattr(twin, "contrast_sets", None), ScannerTwinContrastSetsSchema):
        return
    replay = getattr(getattr(cfg, "universal", None), "replay", None)
    refused = {
        "a network that takes no 'present'": not getattr(network, "reads_presence", False),
        "training.multi_parameter.bloch_consistency_lambda": cfg.bloch_consistency_lambda > 0,
        "training.multi_parameter.scan_policy": getattr(cfg, "scan_policy", None) is not None,
        "training.multi_parameter.universal.replay.verify: simulator": (
            replay is not None and replay.verify == "simulator"
        ),
    }
    if found := [name for name, on in refused.items() if on]:
        raise ValueError(
            f"data.scanner_twin.contrast_sets does not combine with {', '.join(found)}"
        )


def contrast_present(batch: Any, device: torch.device) -> torch.Tensor | None:
    """``[B, N_c]`` 1 for a contrast the item holds; None for a batch of complete sessions."""
    value = read_batch_field(batch, "contrast_present")
    return None if value is None else value.to(device, non_blocking=True)
