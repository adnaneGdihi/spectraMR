"""A collated batch that keeps its aliases through the DataLoader's pin thread.

torch's ``pin_memory`` pins a mapping one value at a time, so two keys bound to one tensor
come back as two pinned copies and cross to the device twice. torch calls an object's own
``pin_memory`` before it treats it as a mapping, so this dict pins each distinct tensor once.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data._utils.pin_memory import pin_memory as _torch_pin


class AliasPinnedBatch(dict):
    """A ``dict`` batch whose ``pin_memory`` pins a tensor bound to several keys once."""

    def pin_memory(self, device: Any = None) -> dict[str, Any]:
        pinned: dict[int, torch.Tensor] = {}
        out: dict[str, Any] = {}
        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                if id(value) not in pinned:
                    pinned[id(value)] = value.pin_memory()
                out[key] = pinned[id(value)]
            else:
                out[key] = _torch_pin(value)
        return out
