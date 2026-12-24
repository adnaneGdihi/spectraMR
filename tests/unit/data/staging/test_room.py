"""Room for copies and the locks around them: full disks, evictors, other jobs, a hung copy."""

from __future__ import annotations

import fcntl
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from spectramr.data.staging import (
    background,
    copier,
    release_leases,
    room,
    stage_files,
)
from spectramr.data.staging.layout import copy_lock_path, dest_path, file_key, stage_dir
from spectramr.data.staging.locks import copy_region, exclusive, locked
from tests.unit.data.staging._fakes import (
    FakeNative,
    _before,
    _cfg,
    _files,
    _pass,
    _wait,
)


def _space(monkeypatch, free: dict[str, int]) -> None:
    monkeypatch.setattr(room, "shared_free", lambda _stage: free["left"])
    monkeypatch.setattr(room, "job_left", lambda _stage: None)


# --- room


def test_a_second_set_counts_the_bytes_the_first_still_has_to_copy(
    tmp_path: Path, native: FakeNative, monkeypatch, caplog
) -> None:
    train, test = _files(tmp_path / "train"), _files(tmp_path / "test")
    size = sum(p.stat().st_size for p in train)
    _space(monkeypatch, {"left": size + 10})
    cfg = _cfg(tmp_path / "l", when_full="read_in_place")
    background.enqueue(cfg, train)
    with caplog.at_level("WARNING"):
        background.enqueue(cfg, test)
    assert "in place" in caplog.text
    assert background.snapshot()["files"] == len(train)


def test_a_file_queued_twice_is_counted_and_copied_once(
    tmp_path: Path, native: FakeNative, monkeypatch
) -> None:
    files = _files(tmp_path)
    _space(monkeypatch, {"left": sum(p.stat().st_size for p in files) + 10})
    cfg = _cfg(tmp_path / "l")
    background.enqueue(cfg, files)
    background.enqueue(cfg, files[:2])
    _pass(files, [0])
    got = _wait()
    assert (got["files"], got["copied"], len(native.registered)) == (5, 5, 5)


def test_a_file_without_room_does_not_stop_smaller_ones(
    tmp_path: Path, native: FakeNative, monkeypatch
) -> None:
    files = _files(tmp_path, 4)
    np.save(files[1], np.zeros((400, 400), dtype=np.float32))
    background.enqueue(_cfg(tmp_path / "l"), files)
    _space(monkeypatch, {"left": 10_000})
    _pass(files, [0, 1, 2, 3])
    got = _wait()
    assert (got["copied"], got["failed"]) == (3, 1)


def test_two_copiers_do_not_both_take_the_last_free_bytes(
    tmp_path: Path, native: FakeNative, monkeypatch
) -> None:
    files = _files(tmp_path, 2)
    size = files[0].stat().st_size
    monkeypatch.setattr(copier, "COPY_THREADS", 2)
    background.enqueue(_cfg(tmp_path / "l"), files)
    free = {"left": size + size // 2}  # room for one of the two
    _space(monkeypatch, free)
    real = copier.ensure_copy

    def slow(*a, **kw):
        time.sleep(0.2)
        out = real(*a, **kw)
        free["left"] -= size
        return out

    monkeypatch.setattr(copier, "ensure_copy", slow)
    _pass(files, [0, 1])
    got = _wait()
    assert (got["copied"], got["failed"]) == (1, 1) and free["left"] >= 0


def test_nothing_is_evicted_for_a_set_over_the_jobs_memory(
    tmp_path: Path, native: FakeNative, monkeypatch
) -> None:
    old, new = _files(tmp_path / "old"), _files(tmp_path / "new")
    kept, _ = stage_files(old, _before(tmp_path / "l"))
    release_leases()
    monkeypatch.setattr(room, "job_left", lambda _stage: 10)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage._replace(free=0))
    cfg = _cfg(tmp_path / "l", when_full="evict", evict_min_age_hours=0.0)
    background.enqueue(cfg, new)
    assert background.snapshot() is None
    assert all(copy.exists() for copy in kept.values())


def test_memory_that_other_jobs_use_counts_on_a_ram_disk(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(room, "on_ram", lambda _p: True)
    monkeypatch.setattr(room, "job_memory_headroom", lambda: None)
    monkeypatch.setattr(room, "node_memory_available", lambda: 1234)
    assert room.free_bytes(tmp_path) == 1234


# --- locks


def test_an_evictor_gets_in_between_overlapping_copies(tmp_path: Path) -> None:
    stage, stop = stage_dir(_cfg(tmp_path / "l")), threading.Event()

    def copies() -> None:
        while not stop.is_set():
            with copy_region(stage):
                time.sleep(0.05)

    workers = [threading.Thread(target=copies, daemon=True) for _ in range(4)]
    for w in workers:
        w.start()
        time.sleep(0.012)
    got = threading.Event()

    def evict() -> None:
        with exclusive(stage):
            got.set()

    threading.Thread(target=evict, daemon=True).start()
    entered = got.wait(2)
    stop.set()
    for w in workers:
        w.join()
    assert entered, "four overlapping copiers kept the evictor out for 2 s"


def test_a_set_queued_during_the_data_build_can_evict_while_this_run_copies(
    tmp_path: Path, native: FakeNative, monkeypatch
) -> None:
    """The patch queue starts its first pass, so the copies, while the build still queues sets."""
    first, second, old = (_files(tmp_path / d, 40) for d in ("first", "second", "old"))
    stage_files(old, _before(tmp_path / "l"))
    release_leases()
    monkeypatch.setattr(copier, "COPY_THREADS", 4)
    monkeypatch.setattr(
        copier.BackgroundStager, "_copyfile", lambda _s, a, b: (time.sleep(0.1), shutil.copy(a, b))
    )
    cfg = _cfg(tmp_path / "l", when_full="evict", evict_min_age_hours=0.0)
    background.enqueue(cfg, first)
    _pass(first, [0])
    time.sleep(0.03)
    usage, size = shutil.disk_usage(tmp_path), first[0].stat().st_size
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage._replace(free=20 * size))
    started = time.monotonic()
    background.enqueue(cfg, second)
    assert time.monotonic() - started < 0.5  # the first set takes 1 s


@pytest.mark.parametrize("held", ["copy", "region"])
def test_close_does_not_wait_for_a_lock_another_job_holds(
    tmp_path: Path, native: FakeNative, held: str
) -> None:
    files, cfg = _files(tmp_path, 1), _cfg(tmp_path / "l")
    background.enqueue(cfg, files)
    stage = stage_dir(cfg)
    dest = dest_path(stage, files[0], file_key(files[0].stat()))
    lock = (
        locked(copy_lock_path(stage, dest), fcntl.LOCK_EX) if held == "copy" else exclusive(stage)
    )
    done = threading.Event()
    with lock:
        _pass(files, [0])
        time.sleep(0.1)
        threading.Thread(target=lambda: (background.close(), done.set()), daemon=True).start()
        finished = done.wait(3)
    done.wait(5)
    assert finished, "close waited for another job's lock"


def test_close_gives_up_on_a_copy_that_hangs(
    tmp_path: Path, native: FakeNative, monkeypatch, caplog
) -> None:
    files, release = _files(tmp_path, 1), threading.Event()
    monkeypatch.setattr(copier, "CLOSE_WAIT_S", 0.2, raising=False)
    monkeypatch.setattr(copier, "ensure_copy", lambda *_a, **_k: (release.wait(10), 0))
    background.enqueue(_cfg(tmp_path / "l"), files)
    _pass(files, [0])
    time.sleep(0.05)
    started = time.monotonic()
    with caplog.at_level("WARNING"):
        background.close()
    waited = time.monotonic() - started
    release.set()
    assert waited < 2 and "did not stop" in caplog.text
