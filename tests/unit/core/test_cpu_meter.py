"""The CPU meter charges each thread's time to its task and to the phase it ran in."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from spectramr.core import cpu_meter


@pytest.fixture(autouse=True)
def _no_meter_left_running():
    yield
    cpu_meter.stop()


def _burn(seconds: float) -> None:
    end = time.thread_time() + seconds
    while time.thread_time() < end:
        pass


def test_each_task_is_charged_in_the_phase_it_ran_in():
    cpu_meter.start(interval_s=0.05)
    with ThreadPoolExecutor(1, thread_name_prefix="snapshot-writer") as pool:
        cpu_meter.set_phase("train")
        _burn(0.4)
        with cpu_meter.phase("validation"):
            pool.submit(_burn, 0.4).result()
            time.sleep(0.1)
        record = cpu_meter.stop()
    phases = record["phases"]
    seconds = {(p, t): c * v["wall_s"] for p, v in phases.items() for t, c in v["cores"].items()}
    assert seconds["train", "main"] > 0.25
    assert seconds["validation", "snapshot_writer"] > 0.25
    assert seconds.get(("train", "snapshot_writer"), 0.0) < 0.15


def test_a_thread_that_ended_between_samples_is_still_counted():
    meter = cpu_meter.start(interval_s=60)
    t = threading.Thread(target=_burn, args=(0.3,))
    t.start()
    t.join()
    # join() can return before the OS thread is gone; until then it is a live "pools" thread.
    deadline = time.monotonic() + 10
    while str(t.native_id) in os.listdir(cpu_meter.TASK_DIR):
        assert time.monotonic() < deadline, "the thread never left /proc"
        time.sleep(0.001)
    meter.sample("train")
    assert meter.record()["phases"]["train"]["cores"]["ended_threads"] > 0


def test_waits_count_only_the_training_thread():
    cpu_meter.start(interval_s=60)

    def wait():
        with cpu_meter.waiting("checkpoint_writer"):
            time.sleep(0.05)

    wait()
    other = threading.Thread(target=wait)
    other.start()
    other.join()
    phases = cpu_meter.stop()["phases"]
    assert 0.04 <= phases["startup"]["main_waited_s"]["checkpoint_writer"] < 0.09


def test_waited_times_the_arrival_of_items_not_their_use():
    def slow():
        for i in range(3):
            time.sleep(0.03)
            yield i

    cpu_meter.start(interval_s=60)
    cpu_meter.set_phase("validation")
    for _ in cpu_meter.waited(slow(), "loader"):
        time.sleep(0.05)
    waits = cpu_meter.stop()["phases"]["validation"]["main_waited_s"]
    assert 0.08 <= waits["loader"] < 0.14


def test_the_timeline_keeps_its_total_when_bins_merge():
    meter = cpu_meter.start(interval_s=60)
    for i in range(200):
        meter._timeline(meter._t0 + i * 60, {"loader": 1.0})
    assert len(meter._bins) <= cpu_meter.MAX_BINS
    assert sum(b.get("loader", 0.0) for b in meter._bins) == pytest.approx(200)


def test_without_a_meter_every_hook_is_a_no_op():
    with cpu_meter.phase("validation"), cpu_meter.waiting("image_writer"):
        cpu_meter.set_phase("train")
    assert cpu_meter.stop() is None


def test_a_platform_without_proc_records_nothing(monkeypatch):
    monkeypatch.setattr(cpu_meter, "TASK_DIR", "/no/such/dir")
    assert cpu_meter.start() is None
