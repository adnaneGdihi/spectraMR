"""The memory a RAM-backed copy may take: the tightest limit above the process's cgroup."""

from __future__ import annotations

import os
from pathlib import Path

from spectramr.core.memory_headroom import (
    cgroup_memory_limit_gb,
    is_memory_backed,
    job_memory_headroom,
    node_memory_available,
)


def _group(at: Path, limit: str, usage: int, cache: int = 0, v1: bool = False) -> None:
    at.mkdir(parents=True, exist_ok=True)
    names = ("limit_in_bytes", "usage_in_bytes") if v1 else ("max", "current")
    (at / f"memory.{names[0]}").write_text(limit)
    (at / f"memory.{names[1]}").write_text(str(usage))
    rows = f"inactive_file {cache}\nactive_file 0\n"
    if v1:  # the plain rows are this group alone; usage includes its children
        rows = f"inactive_file 1\nactive_file 2\ntotal_inactive_file {cache}\ntotal_active_file 0\n"
    (at / "memory.stat").write_text(rows)


def test_an_ancestors_limit_counts_and_page_cache_is_free(tmp_path: Path) -> None:
    _group(tmp_path / "job", "1000", 600, cache=100)
    _group(tmp_path / "job" / "step", "max", 500)
    assert job_memory_headroom(tmp_path, "0::/job/step\n") == 500


def test_no_limit_is_none(tmp_path: Path) -> None:
    _group(tmp_path / "job", "max", 600)
    assert job_memory_headroom(tmp_path, "0::/job\n") is None


def test_version_1_reads_the_memory_controller_only(tmp_path: Path) -> None:
    _group(tmp_path / "memory" / "job", "1000", 250, v1=True)
    _group(tmp_path / "memory", str(2**63 - 4096), 250, v1=True)
    assert job_memory_headroom(tmp_path, "4:cpu,cpuacct:/job\n3:memory:/job\n") == 750


def test_version_1_counts_the_page_cache_of_child_groups(tmp_path: Path) -> None:
    _group(tmp_path / "memory" / "job", "1000", 900, cache=600, v1=True)
    assert job_memory_headroom(tmp_path, "3:memory:/job/step\n") == 700


def test_the_limit_is_the_tightest_level_and_a_sentinel_is_none(tmp_path: Path) -> None:
    gib = 1024**3
    _group(tmp_path / "job", str(8 * gib), 0)
    _group(tmp_path / "job" / "step", str(16 * gib), 0)
    assert cgroup_memory_limit_gb(tmp_path, "0::/job/step\n") == 8.0
    _group(tmp_path / "memory" / "free", str(2**63 - 4096), 0, v1=True)
    assert cgroup_memory_limit_gb(tmp_path, "3:memory:/free\n") is None


def test_the_nodes_available_memory_is_in_bytes(tmp_path: Path) -> None:
    (tmp_path / "meminfo").write_text("MemTotal: 90 kB\nMemAvailable:   7 kB\n")
    assert node_memory_available(tmp_path / "meminfo") == 7 * 1024
    assert node_memory_available(tmp_path / "absent") is None


def test_the_mount_of_a_path_says_whether_it_is_memory(tmp_path: Path) -> None:
    dev = os.stat(tmp_path).st_dev
    line = f"22 1 {os.major(dev)}:{os.minor(dev)} / /x rw - {{}} none rw\n"
    assert is_memory_backed(tmp_path, line.format("tmpfs"))
    assert not is_memory_backed(tmp_path, line.format("nfs4"))
