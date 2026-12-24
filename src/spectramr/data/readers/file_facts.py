"""Per-process store of plain facts about a file version (key names, a header, attribute copies).

A fact is resolved once per question and file version and remembered: a rewrite changes the
file's inode, mtime or size and forces a fresh resolve. Facts hold no file handle, so they are
kept across a fork and spare a later read the native probe that answering them needed.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Hashable
from pathlib import Path

_Key = tuple[str, int, int, int]

#: Facts kept per process, a few per file; each is a small dict or tuple.
MAX_FACTS = 65536
_facts: OrderedDict[tuple[_Key, Hashable], object] = OrderedDict()


def _file_key(path: Path | str) -> _Key:
    stat = os.stat(path)
    return (str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size)


def file_fact[T](path: Path | str, question: Hashable, resolve: Callable[[], T]) -> T:
    """``resolve()`` once per ``question`` and file version; the remembered answer after.

    ``resolve`` must return plain data. A path that cannot be stat'ed, or a ``resolve`` that
    raises, is not remembered.
    """
    try:
        key = _file_key(path)
    except OSError:
        return resolve()
    entry = (key, question)
    if entry in _facts:
        _facts.move_to_end(entry)
        return _facts[entry]  # type: ignore[return-value]
    answer = resolve()
    _facts[entry] = answer
    if len(_facts) > MAX_FACTS:
        _facts.popitem(last=False)
    return answer


def forget_facts() -> None:
    """Drop every remembered fact (tests)."""
    _facts.clear()


__all__ = ["MAX_FACTS", "file_fact", "forget_facts"]
