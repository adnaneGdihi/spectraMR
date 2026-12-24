"""The precomputed NEX-shift store: format, key, header, and the two missing-group policies (#2977)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from spectramr.data.m4raw.nex_shift_store import (
    NexShiftMismatchError,
    NexShiftMissingError,
    NexShiftStore,
    read_shift_groups,
    shift_key,
    write_shift_groups,
)

_PATHS = [Path("/a/2022_T101.h5"), Path("/b/2022_T102.h5"), Path("/c/2022_T103.h5")]
_SHIFTS = [(0.0, 0.0), (0.5, -0.25), (1.0, 0.75)]


def test_the_key_is_the_ordered_file_names_not_the_directories() -> None:
    assert shift_key(_PATHS) == "2022_T101.h5|2022_T102.h5|2022_T103.h5"
    assert shift_key(reversed(list(_PATHS))) != shift_key(_PATHS)


def test_what_is_written_is_what_is_read(tmp_path) -> None:
    write_shift_groups(tmp_path, {shift_key(_PATHS): _SHIFTS})
    assert read_shift_groups(tmp_path) == {shift_key(_PATHS): _SHIFTS}


def test_pairs_and_float64_arrays_are_taken_as_given_and_nothing_is_cast(tmp_path) -> None:
    import numpy as np

    write_shift_groups(tmp_path, {"a": [(np.float64(0.5), 1.0)], "b": np.asarray(_SHIFTS)})
    assert read_shift_groups(tmp_path) == {"a": [(0.5, 1.0)], "b": _SHIFTS}
    for bad in ([(0.0, np.float32(1.0))], np.asarray(_SHIFTS, dtype=np.float32)):
        with pytest.raises(TypeError, match="float64"):
            write_shift_groups(tmp_path, {"c": bad})


def test_an_empty_directory_reads_as_no_groups(tmp_path) -> None:
    assert read_shift_groups(tmp_path) == {}


@pytest.mark.parametrize("field", ["registration_slices", "upsample", "format"])
def test_a_store_made_with_other_settings_is_refused(tmp_path, field) -> None:
    path = write_shift_groups(tmp_path, {shift_key(_PATHS): _SHIFTS})
    payload = json.loads(path.read_text())
    payload[field] += 1
    path.write_text(json.dumps(payload))
    with pytest.raises(NexShiftMismatchError, match=field):
        read_shift_groups(tmp_path)


def test_a_declared_store_with_nothing_in_it_is_an_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match=r"nex_shifts\.json"):
        NexShiftStore.declared(tmp_path, "raise")


def test_a_group_absent_from_the_store_raises_or_defers_by_policy() -> None:
    other = [Path("x_T101.h5"), Path("x_T102.h5")]
    with pytest.raises(NexShiftMissingError, match=r"x_T101\.h5"):
        NexShiftStore({shift_key(_PATHS): _SHIFTS}, "raise").get(other)
    assert NexShiftStore({shift_key(_PATHS): _SHIFTS}, "estimate").get(other) is None


def test_an_entry_of_the_wrong_length_is_refused() -> None:
    store = NexShiftStore({shift_key(_PATHS[:2]): _SHIFTS}, "raise")
    with pytest.raises(NexShiftMismatchError, match="3 shift"):
        store.get(_PATHS[:2])


def test_an_unknown_policy_is_refused() -> None:
    with pytest.raises(ValueError, match="nex_shifts_missing"):
        NexShiftStore({}, "skip")


class TestAtomicWriteAndLock:
    """The native writer publishes the store atomically, merged under a sidecar lock."""

    def test_the_store_is_published_whole_and_leaves_no_temp(self, tmp_path) -> None:
        write_shift_groups(tmp_path, {"g": [(0.0, 1.0)]})
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "nex_shifts.json",
            "nex_shifts.json.lock",
        ]
        assert json.loads((tmp_path / "nex_shifts.json").read_text())["groups"] == {
            "g": [[0.0, 1.0]]
        }

    def test_a_refused_write_keeps_the_old_file(self, tmp_path) -> None:
        path = write_shift_groups(tmp_path, {"g": [(0.0, 1.0)]})
        before = path.read_bytes()
        with pytest.raises(ValueError, match="already holds other shifts"):
            write_shift_groups(tmp_path, {"g": [(0.0, 2.0)]})
        with pytest.raises(TypeError, match="float64"):
            write_shift_groups(tmp_path, {"h": [(0, 1)]})
        assert path.read_bytes() == before

    def test_two_sequential_writers_with_different_groups_both_survive(self, tmp_path) -> None:
        write_shift_groups(tmp_path, {"g1": [(1.0, 2.0)]})
        write_shift_groups(tmp_path, {"g2": [(3.0, 4.0)]})
        assert read_shift_groups(tmp_path) == {"g1": [(1.0, 2.0)], "g2": [(3.0, 4.0)]}

    def test_a_writer_waits_for_the_sidecar_lock(self, tmp_path) -> None:
        import fcntl
        import threading

        tmp_path.mkdir(exist_ok=True)
        holder = os.open(tmp_path / "nex_shifts.json.lock", os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(holder, fcntl.LOCK_EX)
        try:
            done = threading.Event()
            worker = threading.Thread(
                target=lambda: (write_shift_groups(tmp_path, {"g": [(0.0, 0.0)]}), done.set()),
                daemon=True,
            )
            worker.start()
            assert not done.wait(0.3), "writer must block while another holds the lock"
        finally:
            os.close(holder)
        # An NFSv4 client retries a blocked lock with backoff up to 30 s, so release is not a wakeup.
        assert done.wait(60)
        worker.join(timeout=60)
        assert read_shift_groups(tmp_path) == {"g": [(0.0, 0.0)]}
