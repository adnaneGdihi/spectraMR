"""Adapter selection by scan metadata (SPEC-LIFECYCLE-001 F11).

``select`` returns the one adapter whose ``AdapterKey`` equals the scan on every ``match_on``
axis, and raises ``AdapterMismatchError`` otherwise, so a wrong adapter is unreachable without
``override``. The production caller is ``AdapterSwitcher`` (``adapter_switch.py``), driven by
``run_inference_pipeline``. Scan metadata uses the record keys of ``data.splits.group_labels.AXIS_SOURCES``.

Cost: host-side, once per inference volume.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from spectramr.config.schemas.adapter_bank import ADAPTER_KEY_FIELD, AdapterBankConfig, AdapterKey
from spectramr.data.splits.group_labels import GroupLabelError, require_group_tuple
from spectramr.infrastructure.inference.adapter_kinds import key_of

__all__ = ["AdapterBank", "AdapterMismatchError", "AdapterSelectionStamp"]


class AdapterMismatchError(ValueError):
    """No adapter matches the scan, or the bank holds two adapters for one key."""


class AdapterSelectionStamp(TypedDict):
    """What ``select`` decided, for provenance: the adapter, and the override when it was used."""

    adapter: str
    matched_on: list[str]
    override: str | None


@dataclass(frozen=True)
class AdapterBank:
    """A bank configuration and the ``(adapter checkpoint, key)`` pairs found under ``config.path``."""

    config: AdapterBankConfig
    entries: tuple[tuple[Path, AdapterKey], ...]

    @classmethod
    def build(cls, config: AdapterBankConfig) -> "AdapterBank":
        """Read ``lifecycle.adapter_key`` of every ``*.pt`` under ``config.path``.

        Raises:
            AdapterMismatchError: The bank is empty, or two checkpoints hold one key on the
                ``match_on`` axes.
        """
        files = sorted(Path(config.path).glob("*.pt"))
        if not files:
            raise AdapterMismatchError(f"adapter bank {config.path!r} holds no *.pt adapter file")
        entries = tuple((f, key_of(f)) for f in files)
        seen: dict[tuple, Path] = {}
        for path, key in entries:
            axes = tuple(getattr(key, ADAPTER_KEY_FIELD[a]) for a in config.match_on)
            if axes in seen:
                raise AdapterMismatchError(
                    f"{seen[axes].name} and {path.name} are both keyed {axes} on "
                    f"{[a.value for a in config.match_on]}"
                )
            seen[axes] = path
        return cls(config, entries)

    def _describe(self) -> str:
        axes = self.config.match_on
        return "; ".join(
            f"{p.name}: " + ", ".join(f"{a.value}={getattr(k, ADAPTER_KEY_FIELD[a])}" for a in axes)
            for p, k in self.entries
        )

    def _override_entry(self) -> Path:
        name = self.config.override
        hits = [p for p, _ in self.entries if name in (str(p), p.name)]
        if len(hits) != 1:
            raise AdapterMismatchError(
                f"adapter override {name!r} names no entry of the bank; available: {self._describe()}"
            )
        return hits[0]

    def _match(self, scan_meta: Mapping[str, Any]) -> tuple[Path, list[str]]:
        axes = self.config.match_on
        try:
            scan = require_group_tuple(scan_meta, axes, {})
        except GroupLabelError as exc:
            raise AdapterMismatchError(
                f"{exc}; the bank selects on {[a.value for a in axes]}, adapters available: "
                f"{self._describe()}. Pass an explicit override to use an adapter regardless."
            ) from None
        want = {a: getattr(scan, ADAPTER_KEY_FIELD[a]) for a in axes}
        hits = [
            p
            for p, k in self.entries
            if all(getattr(k, ADAPTER_KEY_FIELD[a]) in (None, v) for a, v in want.items())
        ]
        shown = ", ".join(f"{a.value}={v}" for a, v in want.items())
        if len(hits) != 1:
            raise AdapterMismatchError(
                f"scan {shown} matches {len(hits)} adapters; available: {self._describe()}. "
                "Pass an explicit override to use an adapter regardless."
            )
        return hits[0], [f"{a.value}={v}" for a, v in want.items()]

    def select(self, scan_meta: Mapping[str, Any]) -> Path:
        """The adapter whose key equals ``scan_meta`` on every ``match_on`` axis.

        An ``override`` names an adapter of the bank and bypasses the match.

        Raises:
            AdapterMismatchError: No entry (or several) match and no override is set, or the
                override names no entry.
        """
        if self.config.override is not None:
            return self._override_entry()
        return self._match(scan_meta)[0]

    def stamp(self, scan_meta: Mapping[str, Any]) -> AdapterSelectionStamp:
        """The provenance record of ``select(scan_meta)``; ``override`` is set iff it was used."""
        if self.config.override is not None:
            override = self.config.override
            return {"adapter": str(self._override_entry()), "matched_on": [], "override": override}
        path, matched = self._match(scan_meta)
        return {"adapter": str(path), "matched_on": matched, "override": None}
