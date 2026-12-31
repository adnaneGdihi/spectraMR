"""One item of a scanner twin: its drawn values, the scans of its kind, and the keys every kind
shares. All data is SIMULATED."""

from __future__ import annotations

import json
from typing import Any

import torch

from spectramr.data.plane.datasets._scanner_twin_draws import drawn_view, item_record
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_padding import padded_coils

__all__ = ["build_item"]


def build_item(scanner: Any, protocol: str, seeds: dict[str, Any]) -> dict[str, Any]:
    """The item of ``config.item``'s kind, scanned on the view of what it draws."""
    seeds = {"draw_seed": seeds["item_seed"], **seeds}
    at, drawn = drawn_view(
        scanner, seeds["patient_class"], seeds["preset"], seeds.pop("draw_seed"), seeds["coil_seed"],
        seeds["patient_seed"],
    )  # fmt: skip
    try:
        item = item_kind(scanner.config.item).build(at, protocol=protocol, **seeds)
    except ValueError as exc:
        if at is scanner:
            raise
        # The engine's limits show only when a scan is played: say which values did it.
        raise ValueError(f"{exc}; this item drew {json.dumps(drawn, sort_keys=True)}") from exc
    item = padded_coils(scanner.config, seeds["preset"], item)
    metadata = {"simulated": True, **item.get("metadata", {})}
    return {
        **item,
        "slice_index": torch.tensor(0, dtype=torch.int64),
        "contrast": protocol,
        "metadata": metadata | item_record(scanner.config, drawn),
    }
