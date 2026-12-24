"""Header reads of many files on a few threads, in input order."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

__all__ = ["HEADER_THREADS", "map_headers"]

#: The reads wait on the file system with the GIL released, so this is not a CPU thread count.
HEADER_THREADS = 4


def map_headers[P, H](read: Callable[[P], H], paths: Iterable[P]) -> list[H]:
    """``[read(p) for p in paths]``; the first failing path in input order raises its own error."""
    with ThreadPoolExecutor(HEADER_THREADS, thread_name_prefix="headers") as pool:
        return list(pool.map(read, paths))
