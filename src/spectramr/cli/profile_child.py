"""The profiled child process: launch, time cap, and the failure record it leaves.

Split from :mod:`spectramr.cli.profile_cli`, which owns the verb itself.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from spectramr.cli.profile_diagnostics import explain_failure

logger = logging.getLogger(__name__)

#: Wall-clock cap on the profiled child. A profile that has not finished by then is
#: not going to: under ``--gpu`` the Scalene child was measured at 12-25x the
#: unprofiled time, then host-OOM-killed or left holding an idle GPU for hours.
DEFAULT_TIMEOUT_MIN = 30
#: Seconds between the interrupt (lets Scalene write what it has) and the kill.
TIMEOUT_GRACE_S = 120
#: ``timeout(1)``'s exit code, so a capped run is distinguishable from a crash.
TIMEOUT_EXIT_CODE = 124


def _run_child(argv: list[str], log_path: Path, *, timeout_s: float | None = None) -> int:
    """Run the profiled child, teeing its output to the terminal and the log.

    Teed rather than captured: a profiled training run is long, and swallowing
    its progress output until exit would make a working run look hung. When
    ``timeout_s`` elapses the child's whole process group is interrupted (so
    Scalene can still write its profile), killed after :data:`TIMEOUT_GRACE_S`, and
    :data:`TIMEOUT_EXIT_CODE` is returned.
    """
    expired = threading.Event()
    with (
        log_path.open("w", encoding="utf-8") as log_fh,
        subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            # Its own group, so a grandchild holding the pipe is signalled with it.
            start_new_session=True,
        ) as proc,
    ):

        def _signal_group(sig: signal.Signals) -> None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, sig)

        def _terminate() -> None:
            _signal_group(signal.SIGINT)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=TIMEOUT_GRACE_S)
            _signal_group(signal.SIGKILL)

        def _stop() -> None:
            expired.set()
            _terminate()

        timer = threading.Timer(timeout_s, _stop) if timeout_s else None
        if timer is not None:
            timer.daemon = True
            timer.start()
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    log_fh.write(line)
            code = proc.wait()
        except BaseException:
            # A new session no longer receives the terminal's Ctrl-C; pass it on.
            _terminate()
            raise
        finally:
            if timer is not None:
                timer.cancel()
        return TIMEOUT_EXIT_CODE if expired.is_set() else code


def _diagnose(exit_code: int, log_path: Path, timeout_min: float) -> dict[str, Any] | None:
    """The failure record for ``outcome.diagnosis``; a capped run names the cap."""
    if exit_code == 0:
        return None
    if exit_code == TIMEOUT_EXIT_CODE:
        logger.error("Profiled child exceeded --timeout-min=%s and was stopped.", timeout_min)
        return {
            "status": "recognized",
            "exit_code": exit_code,
            "signature": "profile_timeout",
            "summary": f"the profiled child did not finish within {timeout_min} min and was stopped.",
            "remedy": (
                "Profile with --mode cpu-only (Scalene's --gpu mode was measured at 12-25x the "
                "unprofiled time), lower --iterations or --val-batches (validation is not capped "
                "by --iterations), or raise --timeout-min deliberately."
            ),
        }
    return explain_failure(exit_code, log_path)
