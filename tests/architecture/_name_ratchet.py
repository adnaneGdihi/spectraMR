"""Shrink-only ratchet for the one-name-per-class gate.

``_fitness_lib.ratchet`` writes the *current* set in update mode, which records new
offenders along with the removals. This gate's update may only shrink: it writes
``baseline & current``, so a regeneration can drop a fixed alias but can never admit a
new one -- the new entry keeps the gate red until the name itself is removed.

One entry per line; a line starting with ``#`` is a comment. The whole line is the
identity: there is no measurement to clamp, because every count the gate watches is the
number of lines of one kind.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

UPDATE_ENV = "SPECTRAMR_UPDATE_ARCH_BASELINE"


def load(path: Path) -> set[str]:
    if not path.exists():
        raise FileNotFoundError(f"one-name gate baseline missing: {path}")
    return {
        line.rstrip("\n")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def kind_counts(entries: set[str]) -> dict[str, int]:
    """Entries per kind and surface (``alias loss_registry``, ``m2o strategy`` ...)."""
    counts: Counter[str] = Counter()
    for entry in entries:
        kind, rest = entry.split(" ", 1)
        surface = rest.split("[", 1)[0].split(":", 1)[0].split("::", 1)[0]
        counts[f"{kind} {surface}" if kind in {"alias", "m2o"} else kind] += 1
    return dict(sorted(counts.items()))


def write(path: Path, entries: set[str], header: str) -> None:
    summary = "\n".join(f"#   {k}: {n}" for k, n in kind_counts(entries).items())
    body = "\n".join(sorted(entries))
    path.write_text(f"# {header}\n# counts\n{summary}\n{body}\n", encoding="utf-8")


def check(path: Path, current: set[str], header: str, update: bool | None = None) -> set[str]:
    """Return entries in ``current`` absent from the baseline; shrink the file if asked."""
    if update is None:
        update = os.environ.get(UPDATE_ENV) == "1"
    baseline = load(path)
    if update and baseline - current:
        write(path, baseline & current, header)
    return current - baseline
