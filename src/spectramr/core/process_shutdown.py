"""Make a SIGTERM unwind the interpreter, so the workers it started die with it.

Python's default SIGTERM disposition ends the process at once: no ``finally``, no ``atexit``.
``multiprocessing`` stops its daemon children (DataLoader workers) from an ``atexit`` hook, so a
run cut by Slurm (``scancel``, the wall), ``torchrun`` tearing down a rank, or ``timeout`` leaves
the workers, and the forkserver they hang from, running with no parent.

:func:`install_sigterm_exit` turns SIGTERM into an exception on the main thread, which unwinds the
stack and lets that hook run. :func:`reap_children` is the same cleanup callable on its own.
"""

from __future__ import annotations

import atexit
import logging
import multiprocessing
import signal
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)

#: Exit status of a process ended by SIGTERM (128 + 15), which a launcher reads as "terminated".
SIGTERM_EXIT_CODE = 128 + signal.SIGTERM

_installed = False


def reap_children(timeout_s: float = 5.0) -> int:
    """Terminate and join every live ``multiprocessing`` child; returns how many were stopped."""
    children = multiprocessing.active_children()
    for child in children:
        child.terminate()
    for child in children:
        child.join(timeout_s)
        if child.is_alive():
            logger.warning("[shutdown] worker pid=%s ignored terminate(); killing it", child.pid)
            child.kill()
            child.join(timeout_s)
    return len(children)


def install_sigterm_exit(exc: Callable[[], BaseException] | None = None) -> bool:
    """Raise on SIGTERM (default ``SystemExit(143)``) and reap workers at exit; once per process.

    ``exc`` builds the exception; a test runner passes ``KeyboardInterrupt`` because pytest
    keeps running after a ``SystemExit`` raised inside a test. Returns whether it installed.
    Declines off the main thread (``signal.signal`` raises there) and when something other than
    the default handler already owns SIGTERM: a handler somebody chose is not replaced.
    """
    global _installed
    if _installed or threading.current_thread() is not threading.main_thread():
        return False
    if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
        return False
    make = exc or (lambda: SystemExit(SIGTERM_EXIT_CODE))

    def _raise(signum: int, frame: object) -> None:
        raise make()

    signal.signal(signal.SIGTERM, _raise)
    atexit.register(reap_children)
    _installed = True
    return True
