"""Oracle for the rename fixer's key index: the per-path line scanner it replaced.

Kept under ``tests/`` only; ``scripts/ci/migrate_config_keys.py`` answers every lookup
from ``_key_index`` and is held to this scanner here.
"""

from __future__ import annotations

from types import ModuleType


def find_path(
    mck: ModuleType,
    lines: list[str],
    path: list[str],
    lo: int = 0,
    hi: int | None = None,
    depth: int = 0,
) -> tuple[int, int] | None:
    """Line index and indent of the mapping key at ``path``, or ``None``.

    Descends by indentation rather than parsing, so the surrounding file is never
    re-emitted. ``lo``/``hi`` bound the search to the parent's body.
    """
    hi = len(lines) if hi is None else hi
    want = path[0]
    parent_indent: int | None = None
    for i in range(lo, hi):
        line = lines[i]
        if not mck._is_content(line):
            continue
        ind = mck._indent_of(line)
        if parent_indent is None:
            parent_indent = ind
        if ind < parent_indent:
            break
        if ind != parent_indent:
            continue
        key = line.strip().split(":", 1)[0].strip()
        if key != want or ":" not in line:
            continue
        if len(path) == 1:
            return i, ind
        body_lo, body_hi = i + 1, mck._body_end(lines, i, ind, hi)
        return find_path(mck, lines, path[1:], body_lo, body_hi, depth + 1)
    return None
