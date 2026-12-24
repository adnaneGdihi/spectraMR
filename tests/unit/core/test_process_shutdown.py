"""A SIGTERM must end the workers the process started (core/process_shutdown)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from spectramr.core import process_shutdown

_SCRIPT = textwrap.dedent("""
    import multiprocessing, sys, time
    from spectramr.core.process_shutdown import install_sigterm_exit

    if __name__ == "__main__":
        if sys.argv[1] == "install":
            install_sigterm_exit()
        child = multiprocessing.get_context("forkserver").Process(
            target=time.sleep, args=(600,), daemon=True
        )
        child.start()
        print(child.pid, flush=True)
        time.sleep(600)
""")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _run_and_terminate(mode: str) -> tuple[int, int, bool]:
    """Start the script, SIGTERM it, return (exit code, worker pid, worker still alive)."""
    proc = subprocess.Popen(
        [sys.executable, "-c", _SCRIPT, mode],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    worker = int(proc.stdout.readline())
    try:
        proc.terminate()
        code = proc.wait(timeout=30)
        deadline = time.monotonic() + 10
        while _alive(worker) and time.monotonic() < deadline:
            time.sleep(0.1)
        return code, worker, _alive(worker)
    finally:
        if _alive(worker):
            os.kill(worker, signal.SIGKILL)
        proc.stdout.close()


def test_sigterm_ends_the_worker_and_exits_143() -> None:
    code, _, leaked = _run_and_terminate("install")
    assert code == process_shutdown.SIGTERM_EXIT_CODE
    assert not leaked


def test_planted_without_the_handler_sigterm_orphans_the_worker() -> None:
    """The gate's red case: the default disposition leaves the worker running."""
    code, _, leaked = _run_and_terminate("plain")
    assert code == -signal.SIGTERM
    assert leaked


def test_reap_children_terminates_a_live_child_and_counts_it() -> None:
    import multiprocessing

    child = multiprocessing.get_context("forkserver").Process(
        target=time.sleep, args=(600,), daemon=True
    )
    child.start()
    assert process_shutdown.reap_children() >= 1
    assert not child.is_alive()


def test_install_declines_off_the_main_thread(monkeypatch) -> None:
    monkeypatch.setattr(process_shutdown, "_installed", False)
    result: list[bool] = []
    thread = threading.Thread(target=lambda: result.append(process_shutdown.install_sigterm_exit()))
    thread.start()
    thread.join()
    assert result == [False]


def test_install_keeps_a_handler_somebody_chose(monkeypatch) -> None:
    monkeypatch.setattr(process_shutdown, "_installed", False)
    chosen = lambda signum, frame: None  # noqa: E731
    previous = signal.signal(signal.SIGTERM, chosen)
    try:
        assert process_shutdown.install_sigterm_exit() is False
        assert signal.getsignal(signal.SIGTERM) is chosen
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_install_raises_the_requested_exception_and_is_once_only(monkeypatch) -> None:
    monkeypatch.setattr(process_shutdown, "_installed", False)
    monkeypatch.setattr(process_shutdown.atexit, "register", lambda fn: None)
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        assert process_shutdown.install_sigterm_exit(KeyboardInterrupt) is True
        assert process_shutdown.install_sigterm_exit() is False
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous)
