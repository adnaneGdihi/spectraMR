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
import re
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


_NAME = re.compile(r"\[([^\]]+)\]")
_M2O = re.compile(r"^m2o model_registry: (\S+) <- (\S+)$")
#: Kinds that record a model name the factory and registry disagreed on.
_HIDDEN = ("differs ", "factory_only ")


def relabels(baseline: set[str], current: set[str]) -> set[str]:
    """New entries that only relabel a name the baseline already carried as hidden debt.

    A model name whose built class differed from MODEL_REGISTRY's, or that only the
    factory knew, was already a second name for its built class. Making the registry
    report the built class turns that ``differs`` / ``factory_only`` line into an alias
    and many-to-one lines for the same name: the same debt, honestly labelled. Those
    lines are admitted only for names whose hidden entry left the baseline; an alias for
    any other name stays red.
    """
    gone = baseline - current
    names = {m.group(1) for e in gone if e.startswith(_HIDDEN) for m in [_NAME.search(e)] if m}
    new = current - baseline
    m2o = [(_M2O.match(e), e) for e in new]
    classes = {m.group(1) for m, _ in m2o if m and m.group(2) in names}
    admitted = {
        e for e in new if e.startswith("alias ") and (n := _NAME.search(e)) and n.group(1) in names
    }
    admitted |= {e for m, e in m2o if m and (m.group(2) in names or m.group(1) in classes)}
    for table in (e for e in new if e.startswith("alias_table ")):
        source = table.split(" ", 1)[1].split(" ", 1)[0]
        rows = [e for e in current if e.startswith(f"alias {source}[")]
        if rows and all(e in admitted or e in baseline for e in rows):
            admitted.add(table)
    return admitted


def check(path: Path, current: set[str], header: str, update: bool | None = None) -> set[str]:
    """Return entries in ``current`` absent from the baseline; shrink the file if asked."""
    if update is None:
        update = os.environ.get(UPDATE_ENV) == "1"
    baseline = load(path)
    relabelled = relabels(baseline, current)
    new = current - baseline - relabelled
    if update and (baseline - current or relabelled):
        write(path, (baseline & current) | relabelled, header)
    return new
