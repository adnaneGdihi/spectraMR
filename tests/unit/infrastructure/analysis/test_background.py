"""Reading, hashing and writing on threads."""

import hashlib
import threading
import time
from dataclasses import replace

import numpy as np
import pytest
import torch

from spectramr.data.analysis import Image, get_kind
from spectramr.infrastructure.analysis import background
from spectramr.infrastructure.analysis.background import Hashes, Writes, each

SERIES = Image(torch.zeros(2, 2, 2, 3), np.eye(4))


@pytest.fixture(autouse=True)
def _four_cpus(monkeypatch) -> None:
    monkeypatch.setattr(background, "workers", lambda: 4)


def test_each_keeps_the_order_and_raises_the_error() -> None:
    assert each(lambda i: (time.sleep(0.01 * (3 - i)), i)[1], range(3)) == [0, 1, 2]
    with pytest.raises(ZeroDivisionError):
        each(lambda i: 1 / i, [1, 0])


def test_no_more_threads_than_cpus(monkeypatch) -> None:
    monkeypatch.setattr(background, "workers", lambda: 1)
    assert each(lambda _: threading.current_thread(), [0, 1]) == [threading.current_thread()] * 2


def test_hashes_are_filled_in(tmp_path) -> None:
    (tmp_path / "a").write_bytes(b"abc")
    hashes = Hashes()
    record = hashes.record(tmp_path / "a")
    hashes.fill()
    assert record["sha256"] == hashlib.sha256(b"abc").hexdigest()


def test_two_series_wait_at_most_and_all_are_written(tmp_path) -> None:
    live, most, lock = 0, 0, threading.Lock()

    def write(path, value) -> None:
        nonlocal live, most
        with lock:
            live += 1
            most = max(most, live)
        time.sleep(0.02)
        path.touch()
        with lock:
            live -= 1

    kind = replace(get_kind("series"), write=write)
    with Writes() as writes:
        for i in range(6):
            writes.put("step", kind, tmp_path / str(i), SERIES)
    assert most == 2 and len(list(tmp_path.iterdir())) == 6


def test_a_failed_write_is_raised_and_names_its_step(tmp_path) -> None:
    def write(path, value) -> None:
        raise OSError("disk full")

    writes = Writes()
    with pytest.raises(OSError, match="disk full"), writes:
        writes.put("early", replace(get_kind("series"), write=write), tmp_path / "a", SERIES)
    assert writes.failed == "early"
