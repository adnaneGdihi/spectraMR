"""What a process must end before it exits: the device feeds, then the loader passes.

A feed may run on a thread that waits in a loader pass, and a pass in use cannot be closed from
another thread, so the feeds end first. One that fails to close does not keep the others open.
"""

from __future__ import annotations

import atexit
import logging
import weakref
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["track_feed", "track_pass"]

_FEEDS: weakref.WeakSet = weakref.WeakSet()
_PASSES: weakref.WeakSet = weakref.WeakSet()


def track_feed(feed: Any) -> Any:
    _FEEDS.add(feed)
    return feed


def track_pass(live: Any) -> Any:
    _PASSES.add(live)
    return live


@atexit.register
def _close_all() -> None:
    for one in (*_FEEDS, *_PASSES):
        try:
            one.close()
        except Exception as exc:
            logger.warning("[data] %s was left open at exit: %s", type(one).__name__, exc)
