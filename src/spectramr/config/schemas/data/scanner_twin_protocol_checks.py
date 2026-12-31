"""What a protocol asks of the scanners and the matrix of a run."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_grid import pair

__all__ = ["check_protocols", "fat_share"]


def fat_share(protocol: str, row: Any, on_scanner: Any) -> Any:
    """The fat suppression of ``row``, the protocol ``protocol``, where a scanner's own setting is
    ``on_scanner``."""
    if isinstance(on_scanner, dict):
        return on_scanner.get(protocol, row.fat_suppression)
    return row.fat_suppression if on_scanner is None else on_scanner


def check_protocols(config: Any) -> None:
    """A protocol's own matrix fits the run's, and ``min_amplitude`` is read by a played one."""
    rows = pair(config.matrix)[0]
    for name, scanner in config.scanners.items():
        named = scanner.fat_suppression if isinstance(scanner.fat_suppression, dict) else {}
        if unknown := sorted(set(named) - set(config.protocols)):
            raise ValueError(
                f"scanner_twin.scanners.{name}.fat_suppression names unknown protocols {unknown}"
            )
    for name, p in config.protocols.items():
        m = p.matrix
        if m is not None and (m % 2 or m > rows or 2 * rows % m):
            raise ValueError(
                f"scanner_twin.protocols.{name}.matrix {m} must be even, at most matrix "
                f"{config.matrix} and a divisor of {2 * rows}"
            )
        default = type(p).model_fields["min_amplitude"].default
        played = not p.closed_form or any(s.played for s in config.scanners.values())
        played |= config.spin_physics is not None
        if p.min_amplitude != default and not played:
            raise ValueError(
                f"scanner_twin.protocols.{name}.min_amplitude is read by a played sequence: a "
                "spin echo on scanners without concomitant fields or errors has a closed form"
            )
