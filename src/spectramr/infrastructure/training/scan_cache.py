"""Simulated scans kept on the device: the least recently used go first, the bound is in bytes, and
what every scan of a scene shares is kept once. The noise-free reference is kept only for a mapping
network trained on it. SIMULATED data."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

__all__ = ["ScanCache"]

_SHARED = 128  # coil maps and shadings, one per scene and kind of scan


def _bytes(scan: Any) -> int:
    tensors = (scan.measured, scan.mask, scan.noise_std, scan.reference)
    return sum(t.numel() * t.element_size() for t in tensors)


class ScanCache:
    def __init__(self, max_bytes: int) -> None:
        self.max_bytes, self.bytes = max_bytes, 0
        self.keep_reference = False
        self._scans: OrderedDict[Hashable, Any] = OrderedDict()
        self._shared: OrderedDict[Hashable, tuple[Any, Any]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._scans)

    def get(self, key: Hashable, shared: Hashable, make: Callable[[], Any]) -> Any:
        """The scan of ``key``, made if absent. ``shared`` names those with its coils and shading."""
        if (scan := self._scans.get(key)) is not None:
            self._scans.move_to_end(key)
            return scan
        scan = make()
        coils, shading = self._shared.setdefault(shared, (scan.coils, scan.shading))
        self._shared.move_to_end(shared)
        while len(self._shared) > _SHARED:
            self._shared.popitem(last=False)
        reference = scan.reference if self.keep_reference else scan.measured.new_empty(0)
        scan = scan._replace(reference=reference, coils=coils, shading=shading)
        self._scans[key] = scan
        self.bytes += _bytes(scan)
        while self._scans and self.bytes > self.max_bytes:
            self.bytes -= _bytes(self._scans.popitem(last=False)[1])
        return scan
