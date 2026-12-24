"""``data.staging`` eviction: LRU order, live leases, minimum age, fallbacks, stale partials."""

from __future__ import annotations

import fcntl
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from spectramr.config.schemas.data import DataStagingConfigSchema
from spectramr.data.staging import (
    StagingNoSpaceError,
    layout,
    release_leases,
    stage_files,
)
from spectramr.data.staging.evict import remove_stale_partials
from spectramr.data.staging.layout import (
    copy_lock_path,
    dest_path,
    file_key,
    set_files,
    set_key_of,
    stage_dir,
)
from spectramr.data.staging.locks import locked

_HOLD = """
import sys
from pathlib import Path
from spectramr.config.schemas.data import DataStagingConfigSchema
from spectramr.data.staging import stage_files
cfg = DataStagingConfigSchema(mode="node_local", root=sys.argv[1], min_free_gb=0.0)
stage_files([Path(p) for p in sys.argv[2:]], cfg)
print("leased", flush=True)
sys.stdin.readline()
"""


def _cfg(root: Path, **kw) -> DataStagingConfigSchema:
    kw.setdefault("min_free_gb", 0.0)
    return DataStagingConfigSchema(mode="node_local", root=str(root), **kw)


def _src(base: Path, name: str, nbytes: int = 1000) -> Path:
    path = base / "src" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes([len(name) % 256]) * nbytes)
    return path


def _stage_and_release(path: Path, cfg: DataStagingConfigSchema) -> Path:
    """Stage one file, then drop this process's leases so the entry is evictable."""
    mapping, _ = stage_files([path], cfg)
    release_leases()
    return mapping[path]


def _age(cfg: DataStagingConfigSchema, sources: list[Path], hours: float) -> None:
    """Backdate the lease of the set that staging ``sources`` in one call would form."""
    stage = stage_dir(cfg)
    dests = [dest_path(stage, s, file_key(s.stat())) for s in sources]
    stamp = time.time() - hours * 3600
    lease = set_files(stage, set_key_of(dests))[0]
    os.utime(lease, (stamp, stamp))


def _fake_free(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    real = shutil.disk_usage

    def fake(path):
        usage = real(path)
        return type(usage)(usage.total, usage.used, free)

    monkeypatch.setattr(shutil, "disk_usage", fake)


def test_least_recently_used_unleased_entry_is_evicted_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path / "local", when_full="evict", evict_min_age_hours=1.0)
    a, b, c, d = (_src(tmp_path, n) for n in ("a.pt", "b.pt", "c.pt", "d.pt"))
    staged_a = _stage_and_release(a, cfg)
    _age(cfg, [a], 5)
    staged_b = _stage_and_release(b, cfg)
    _age(cfg, [b], 3)
    staged_c = _stage_and_release(c, cfg)  # fresh: inside evict_min_age_hours
    _fake_free(monkeypatch, 0)

    _, report = stage_files([d], cfg)

    assert not staged_a.exists()
    assert staged_b.exists() and staged_c.exists()
    assert report.evicted == 1 and report.bytes_evicted == 1000
    assert report.copied == 1


def test_a_leased_entry_held_by_another_process_survives_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path / "local", when_full="evict", evict_min_age_hours=0.0)
    x, y, z = (_src(tmp_path, n) for n in ("x.pt", "y.pt", "z.pt"))
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(tmp_path / "local"), str(x)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "leased"
        staged_x = dest_path(stage_dir(cfg), x, file_key(x.stat()))
        staged_y = _stage_and_release(y, cfg)
        _age(cfg, [x], 10)
        _age(cfg, [y], 10)
        _fake_free(monkeypatch, 0)

        _, report = stage_files([z], cfg)

        assert staged_x.exists(), "a live job's leased entry was evicted"
        assert not staged_y.exists()
        assert report.evicted == 1
    finally:
        holder.stdin.write("\n")
        holder.stdin.flush()
        holder.wait(timeout=60)


def test_entries_used_within_min_age_are_protected_and_read_in_place_is_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = _cfg(tmp_path / "local", when_full="evict", evict_min_age_hours=6.0)
    a, b = _src(tmp_path, "a.pt"), _src(tmp_path, "b.pt")
    staged_a = _stage_and_release(a, cfg)  # just used: well inside six hours
    _fake_free(monkeypatch, 0)

    with caplog.at_level(logging.WARNING):
        mapping, report = stage_files([b], cfg)

    assert staged_a.exists()
    assert report.in_place and report.evicted == 0
    assert mapping[b] == b
    assert "in place" in caplog.text


def test_when_full_after_evict_raise_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(
        tmp_path / "local",
        when_full="evict",
        when_full_after_evict="raise",
        evict_min_age_hours=6.0,
    )
    _stage_and_release(_src(tmp_path, "a.pt"), cfg)
    _fake_free(monkeypatch, 0)
    with pytest.raises(StagingNoSpaceError, match="after evicting 0 entries"):
        stage_files([_src(tmp_path, "b.pt")], cfg)


def test_eviction_never_touches_another_users_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path / "local", when_full="evict", evict_min_age_hours=0.0)
    alice_src = _src(tmp_path, "alice.pt")
    monkeypatch.setattr(layout, "user_name", lambda: "alice")
    staged_alice = _stage_and_release(alice_src, cfg)
    _age(cfg, [alice_src], 10)
    monkeypatch.setattr(layout, "user_name", lambda: "bob")
    _fake_free(monkeypatch, 0)

    _, report = stage_files([_src(tmp_path, "bob.pt")], cfg)

    assert staged_alice.exists()
    assert report.evicted == 0 and report.in_place


def test_stale_partial_with_a_free_lock_is_removed_and_a_held_one_is_kept(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "local")
    src = _src(tmp_path, "p.pt")
    staged = _stage_and_release(src, cfg)
    stale = staged.with_name(f"{staged.name}.partial.999999")
    stale.write_bytes(b"half")
    assert remove_stale_partials(stage_dir(cfg)) == 1
    assert not stale.exists()

    live = staged.with_name(f"{staged.name}.partial.888888")
    live.write_bytes(b"copying")
    with locked(copy_lock_path(stage_dir(cfg), staged), fcntl.LOCK_EX):  # a copier is active
        assert remove_stale_partials(stage_dir(cfg)) == 0
    assert live.exists()


def test_a_partial_left_by_a_killed_copier_is_cleared_by_the_next_copy(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "local")
    src = _src(tmp_path, "k.pt")
    dest = dest_path(stage_dir(cfg), src, file_key(src.stat()))
    dest.parent.mkdir(parents=True)
    leftover = dest.with_name(f"{dest.name}.partial.424242")
    leftover.write_bytes(b"half")

    _, report = stage_files([src], cfg)

    assert report.copied == 1
    assert not leftover.exists()
    assert dest.read_bytes() == src.read_bytes()


def test_a_shared_member_outlives_the_set_that_leased_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Set A = {f1, f2} is old and free; set B = {f2, f3} is held by another process."""
    cfg = _cfg(tmp_path / "local", when_full="evict", evict_min_age_hours=0.0)
    f1, f2, f3, f4, f5 = (_src(tmp_path, f"{n}.pt") for n in ("f1", "f2", "f3", "f4", "f5"))
    stage_files([f1, f2], cfg)
    release_leases()
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(tmp_path / "local"), str(f2), str(f3)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "leased"
        _age(cfg, [f1, f2], 10)
        _fake_free(monkeypatch, 0)

        _, report = stage_files([f4], cfg)

        assert report.evicted == 1
        assert not dest_path(stage_dir(cfg), f1, file_key(f1.stat())).exists()
        assert dest_path(stage_dir(cfg), f2, file_key(f2.stat())).exists(), "B still needs f2"
        assert dest_path(stage_dir(cfg), f3, file_key(f3.stat())).exists()
    finally:
        holder.stdin.write("\n")
        holder.stdin.flush()
        holder.wait(timeout=60)
    _age(cfg, [f2, f3], 10)
    _fake_free(monkeypatch, 0)

    stage_files([f5], cfg)

    assert not dest_path(stage_dir(cfg), f2, file_key(f2.stat())).exists()
    assert not dest_path(stage_dir(cfg), f3, file_key(f3.stat())).exists()
    release_leases()
