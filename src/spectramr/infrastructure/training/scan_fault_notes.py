"""What was wrong with each scan an agent took, from the simulator's record of the condition it played
(:mod:`~spectramr.data.plane.datasets._scanner_twin_faults`). SIMULATED data."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

import torch

from spectramr.core.scan_faults import FAULT_NAMES, encode_strength
from spectramr.data.plane.datasets._scanner_twin_faults import scan_record

__all__ = ["NOTE_WIDTH", "FaultNotes", "error_faults", "read_columns"]

_F = len(FAULT_NAMES)
#: Encoded strength of each fault, whether it is known, and the rms of the motion path along its six axes.
NOTE_WIDTH = 2 * _F + 6
_PATH_SCALE = 3.0  # mm and degrees, that of the network's own motion output
_KEPT = 8192


def read_columns(names: list[str]) -> list[int]:
    """The columns of a note that state the faults ``names``."""
    at = [FAULT_NAMES.index(n) for n in names]
    path = list(range(2 * _F, NOTE_WIDTH)) if "motion" in names else []
    return [*at, *(_F + i for i in at), *path]


def error_faults(notes: torch.Tensor) -> torch.Tensor:
    """``[B, F]`` of ``notes`` ``[B, M, NOTE_WIDTH]``: the encoded largest strength of each fault over the
    scans had, which is what a network's ``faults`` output is trained on."""
    if notes.shape[-1] != NOTE_WIDTH:
        raise RuntimeError("scan_agent: the faults of the scans were not kept")
    return notes[..., :_F].amax(1)


class FaultNotes:
    """The note of each scan kept. All its entries are at least 0, so the note of an average is the
    largest of its repeats."""

    def __init__(self, menu: Any) -> None:
        self.menu = menu
        self._notes: OrderedDict[Hashable, torch.Tensor] = OrderedDict()

    def write(self, key: Hashable, protocol: str, condition: Any, maps: Any, scan: Any) -> None:
        record = scan_record(
            self.menu.config, self.menu.anatomy, [protocol], condition, maps, [scan]
        )
        path = record["motion_path"][0].square().mean(-1).sqrt() / _PATH_SCALE
        code = encode_strength(record["fault_strength"][0])
        self._notes[key] = torch.cat([code, record["fault_known"][0], path])
        while len(self._notes) > _KEPT:
            self._notes.popitem(last=False)

    def read(self, key: Hashable, again: Callable[[], Any]) -> torch.Tensor:
        """``again`` simulates a scan whose note was let go while the scan itself was kept."""
        if key not in self._notes:
            again()
        self._notes.move_to_end(key)
        return self._notes[key]
