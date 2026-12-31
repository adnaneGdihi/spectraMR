"""Pause cyclic garbage collection around allocation-heavy, garbage-free work."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def gc_paused() -> Iterator[None]:
    """Disable cyclic GC for the block and restore the previous state, also on error.

    Bulk imports allocate long-lived objects, so the collections they trigger free next to nothing.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()
