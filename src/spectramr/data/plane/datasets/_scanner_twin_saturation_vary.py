"""What a saturation item says of its own scan: the head pose of each image, the patient's own pool
values and how far their asymmetry is from people. All data is SIMULATED."""

from __future__ import annotations

import json
from typing import Any

import torch

__all__ = ["varied_facts"]


def varied_facts(row: Any, scan: Any, device: torch.device) -> dict[str, Any]:
    """``motion`` ``[I, 3]`` (tx mm, ty mm, rz degrees) of the input ``scan``, and in ``metadata`` as JSON
    the spread of its pools, both only where ``row``, the ``saturation`` block, asks for it; and
    ``asymmetry_check`` of a CEST scan, how far the library's asymmetry is from people."""
    facts: dict[str, Any] = {}
    if row.motion is not None:
        facts["motion"] = torch.as_tensor(scan.motion, dtype=torch.float32, device=device)
    notes = {
        "pool_spread": scan.record["pools"].get("spread"),
        "asymmetry_check": scan.record.get("asymmetry_check"),
    }
    if notes := {k: json.dumps(v, sort_keys=True) for k, v in notes.items() if v is not None}:
        facts["metadata"] = notes
    return facts
