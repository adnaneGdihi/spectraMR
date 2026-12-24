"""The background snapshot writer: off the caller's thread, ordered, bounded, fail-soft."""

from __future__ import annotations

import threading
import time

import pytest

from spectramr.core import snapshot_trace as st
from spectramr.core.snapshot_trace import SnapshotTrace
from spectramr.infrastructure.training.snapshot.background import BackgroundTraceWriter


def _trace(step: int) -> SnapshotTrace:
    return SnapshotTrace(phase="train", step=step)


def test_submit_returns_before_a_slow_write_finishes() -> None:
    release = threading.Event()
    done: list[int] = []

    def write(trace, head):
        release.wait(5)
        done.append(trace.step)
        return trace.step

    w = BackgroundTraceWriter(write)
    t0 = time.perf_counter()
    w.submit(_trace(1), {})
    assert time.perf_counter() - t0 < 0.5 and done == []
    release.set()
    w.close()
    assert done == [1] and w.written == 1


def test_writes_run_on_one_thread_that_is_not_the_caller() -> None:
    threads: set[str] = set()

    def write(trace, head):
        threads.add(threading.current_thread().name)
        return trace.step

    w = BackgroundTraceWriter(write)
    for step in range(4):
        w.submit(_trace(step), {})
    w.close()
    (name,) = threads
    assert name.startswith("snapshot-writer") and name != threading.current_thread().name


def test_writes_keep_submission_order() -> None:
    order: list[int] = []
    w = BackgroundTraceWriter(lambda t, h: order.append(t.step))
    for step in range(6):
        w.submit(_trace(step), {})
    w.close()
    assert order == list(range(6))


def test_a_full_queue_blocks_the_caller_on_the_oldest_write() -> None:
    release = threading.Event()
    w = BackgroundTraceWriter(lambda t, h: release.wait(5), max_pending=1)
    w.submit(_trace(1), {})
    blocked = threading.Thread(target=w.submit, args=(_trace(2), {}))
    blocked.start()
    blocked.join(0.3)
    assert blocked.is_alive()  # waiting for write 1
    release.set()
    blocked.join(5)
    assert not blocked.is_alive()
    w.close()


def test_a_failed_write_is_counted_and_logged_not_raised(caplog) -> None:
    def write(trace, head):
        raise OSError("disk full")

    w = BackgroundTraceWriter(write)
    w.submit(_trace(3), {})
    w.close()
    assert w.failures == 1 and w.written == 0
    assert "train step 3 not written: disk full" in caplog.text


def test_close_is_idempotent_and_refuses_later_submits() -> None:
    w = BackgroundTraceWriter(lambda t, h: None)
    w.close()
    w.close()
    with pytest.raises(RuntimeError, match="after close"):
        w.submit(_trace(1), {})


def test_max_pending_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="max_pending"):
        BackgroundTraceWriter(lambda t, h: None, max_pending=0)


def test_provenance_states_one_lowered_priority_thread() -> None:
    w = BackgroundTraceWriter(lambda t, h: None)
    w.submit(_trace(1), {})
    w.drain()
    record = w.provenance()
    w.close()
    assert record["mode"] == "background" and record["threads"] == 1
    assert record["lowered_priority"] in (True, False)


def test_provenance_is_stamped_before_the_first_submit() -> None:
    writer = BackgroundTraceWriter(lambda trace, head: None)
    try:
        assert writer.provenance()["lowered_priority"] is not None
    finally:
        writer.close()


def test_the_trace_is_settled_on_the_writer_thread_before_the_write() -> None:
    seen: list[tuple[str, bool]] = []
    trace = _trace(1)
    trace.stages.append(
        st.Stage(
            "loader",
            "m",
            {},
            {},
            {},
            "",
            settle=lambda s: seen.append((threading.current_thread().name, True)),
        )
    )

    def write(tr, head):
        seen.append(("write", tr.stages[0].settle is None))
        return tr.step

    w = BackgroundTraceWriter(write)
    w.submit(trace, {})
    w.close()
    assert seen[0][0].startswith("snapshot-writer") and seen[1] == ("write", True)
