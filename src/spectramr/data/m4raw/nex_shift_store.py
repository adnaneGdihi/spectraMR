"""Precomputed NEX-registration shifts for the M4Raw repetition route (#2977).

``nex_registration: translation`` needs one in-plane shift per repetition of a group.
Estimating it costs a read of the group's central slices from every repetition plus a
phase correlation, and the estimate lived in a per-process cache that every DataLoader
worker rebuilds each epoch. A store holds the shifts once: ``<root>/nex_shifts.json``,
keyed by the group's loaded repetition file names, written by
``scripts/precompute_m4raw_nex_shifts.py`` with the same :func:`group_shifts` the loader
falls back to. A header carries the window and upsampling the shifts were estimated
with; a store made with other settings is refused. The file has one owner, the native
``core/shift_store.rs``; the two functions here only convert arguments and errors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

from spectramr.core import native_extension

__all__ = [
    "VALID_NEX_SHIFTS_MISSING",
    "NexShiftMismatchError",
    "NexShiftMissingError",
    "NexShiftStore",
    "read_shift_groups",
    "shift_key",
    "write_shift_groups",
]

#: ``raise`` stops on a group absent from the store; ``estimate`` falls back to the loader's estimate.
VALID_NEX_SHIFTS_MISSING: frozenset[str] = frozenset({"raise", "estimate"})

_FILENAME = "nex_shifts.json"


class NexShiftMismatchError(ValueError):
    """The store was written with another format, window or upsampling than the loader uses."""


class NexShiftMissingError(KeyError):
    """A group the loader registers has no entry in the store."""


def shift_key(rep_paths: Sequence[str | Path]) -> str:
    """The store key of a group: the loaded repetition file names, in order."""
    return "|".join(Path(p).name for p in rep_paths)


def _native() -> ModuleType:
    return native_extension.extension_for(
        "the NEX shift store (native core/shift_store.rs)",
        ("read_shift_groups", "write_shift_groups"),
    )


def read_shift_groups(root: str | Path) -> dict[str, list[tuple[float, float]]]:
    """Every group's shifts under ``root``; ``{}`` when nothing has been written there."""
    try:
        groups = _native().read_shift_groups(Path(root))
    except ValueError as exc:
        raise NexShiftMismatchError(str(exc)) from None
    return dict(groups)


def write_shift_groups(
    root: str | Path, groups: Mapping[str, Sequence[tuple[float, float]]]
) -> Path:
    """Merge ``groups`` into the store under ``root``; shifts are ``(float, float)`` pairs or a
    float64 ``(n, 2)`` array, never cast.

    The native writer merges under an exclusive lock on the ``.lock`` sidecar and publishes
    atomically; a group already stored with other shifts raises instead of being replaced.
    """
    return Path(_native().write_shift_groups(Path(root), list(groups.items())))


class NexShiftStore:
    """Read side of the store: one lookup per group, loaded once with the dataset."""

    def __init__(self, groups: Mapping[str, list[tuple[float, float]]], missing: str) -> None:
        if missing not in VALID_NEX_SHIFTS_MISSING:
            raise ValueError(
                f"[M4Raw] Unknown nex_shifts_missing: {missing!r}. "
                f"Valid: {sorted(VALID_NEX_SHIFTS_MISSING)}"
            )
        self._groups = dict(groups)
        self._missing = missing

    @classmethod
    def declared(cls, root: str | Path, missing: str) -> NexShiftStore:
        """The store under ``root``; an empty one is an error, not an empty cache."""
        groups = read_shift_groups(root)
        if not groups:
            raise FileNotFoundError(
                f"[M4Raw] data.nex_shift_root={str(root)!r} holds no {_FILENAME}; run "
                "scripts/precompute_m4raw_nex_shifts.py --out that directory."
            )
        return cls(groups, missing)

    def get(self, rep_paths: Sequence[str | Path]) -> list[tuple[float, float]] | None:
        """The group's shifts, or ``None`` under ``estimate`` when it has none; raises under ``raise``."""
        entry = self._groups.get(shift_key(rep_paths))
        if entry is None and self._missing == "raise":
            raise NexShiftMissingError(
                f"[M4Raw] no precomputed shifts for {shift_key(rep_paths)!r}; extend the store "
                "with scripts/precompute_m4raw_nex_shifts.py or set data.nex_shifts_missing: estimate."
            )
        if entry is not None and len(entry) != len(rep_paths):
            raise NexShiftMismatchError(
                f"[M4Raw] the store holds {len(entry)} shift(s) for a group of {len(rep_paths)} "
                f"repetition(s): {shift_key(rep_paths)!r}."
            )
        return entry
