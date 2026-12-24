"""``data.staging`` isolation: versioned copies, per-user roots, knob validators, the rank barrier."""

from __future__ import annotations

import os
import socket
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data import DataStagingConfigSchema
from spectramr.data.staging import (
    barrier_after_staging,
    layout,
    leased_count,
    open_staging_group,
    release_leases,
    stage_files,
    stage_subtree,
)


def _cfg(root: Path, **kw) -> DataStagingConfigSchema:
    kw.setdefault("min_free_gb", 0.0)
    return DataStagingConfigSchema(mode="node_local", root=str(root), **kw)


def _src(base: Path, name: str, payload: bytes) -> Path:
    path = base / "src" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def test_a_changed_source_gets_a_new_version_and_the_old_copy_is_untouched(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "local")
    src = _src(tmp_path, "vol.h5", b"old-bytes")
    old_map, _ = stage_files([src], cfg)
    old = old_map[src]
    release_leases()

    src.write_bytes(b"new-bytes-longer")
    new_map, report = stage_files([src], cfg)
    new = new_map[src]

    assert new != old
    assert new.name == old.name == "vol.h5", "the basename must survive: readers dispatch on it"
    assert old.read_bytes() == b"old-bytes"
    assert new.read_bytes() == b"new-bytes-longer"
    assert report.copied == 1
    release_leases()


def test_subtree_names_are_versioned_as_a_set(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "local")
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "a.pt").write_bytes(b"a1")
    first = Path(stage_subtree(cfg, maps, ["a.pt"]))
    (maps / "a.pt").write_bytes(b"a2222")
    second = Path(stage_subtree(cfg, maps, ["a.pt"]))
    release_leases()
    assert first != second
    assert (first / "a.pt").read_bytes() == b"a1"
    assert (second / "a.pt").read_bytes() == b"a2222"


def test_stage_dir_is_private_and_two_users_do_not_collide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path / "local")
    monkeypatch.setattr(layout, "user_name", lambda: "alice")
    alice = layout.stage_dir(cfg)
    monkeypatch.setattr(layout, "user_name", lambda: "bob")
    bob = layout.stage_dir(cfg)

    assert alice != bob
    assert alice.parent.parent == tmp_path / "local" and bob.parent.parent == tmp_path / "local"
    for path in (alice, bob):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_a_user_directory_with_the_wrong_mode_is_repaired_to_0700(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "local")
    user_dir = tmp_path / "local" / layout.user_name()
    user_dir.mkdir(parents=True)
    os.chmod(user_dir, 0o755)
    layout.stage_dir(cfg)
    assert stat.S_IMODE(user_dir.stat().st_mode) == 0o700


def test_the_user_name_comes_from_the_uid_not_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USER", "not-the-real-user")
    monkeypatch.setenv("LOGNAME", "not-the-real-user")
    assert layout.user_name() != "not-the-real-user"


def test_root_must_be_absolute() -> None:
    with pytest.raises(ValueError, match="absolute"):
        DataStagingConfigSchema(mode="node_local", root="relative/stage")


def test_when_full_defaults_to_evict_and_rejects_unknown_values() -> None:
    assert DataStagingConfigSchema().when_full == "evict"
    with pytest.raises(ValidationError):
        DataStagingConfigSchema(when_full="bogus")


def test_when_full_after_evict_rejects_evict() -> None:
    assert DataStagingConfigSchema().when_full_after_evict == "read_in_place"
    with pytest.raises(ValidationError):
        DataStagingConfigSchema(when_full_after_evict="evict")


def test_evict_min_age_hours_must_not_be_negative() -> None:
    assert DataStagingConfigSchema().evict_min_age_hours == 6.0
    with pytest.raises(ValidationError):
        DataStagingConfigSchema(evict_min_age_hours=-1)


def test_barrier_timeout_must_be_positive() -> None:
    assert DataStagingConfigSchema().barrier_timeout_s == 7200.0
    with pytest.raises(ValidationError):
        DataStagingConfigSchema(barrier_timeout_s=0)


def test_barrier_is_a_no_op_without_a_process_group(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "local")
    group = open_staging_group(cfg)
    assert group is None
    barrier_after_staging(cfg, group)


def test_barrier_is_skipped_for_mode_off(tmp_path: Path) -> None:
    assert open_staging_group(DataStagingConfigSchema(root=str(tmp_path))) is None


def test_each_call_holds_one_lease_for_its_whole_set(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "local")
    files = [_src(tmp_path, f"f{i}.pt", b"x" * i) for i in range(3)]
    before = leased_count()
    stage_files(files, cfg)
    assert leased_count() == before + 1
    release_leases()
    assert leased_count() == 0


def test_two_thousand_files_hold_a_handful_of_fds(tmp_path: Path) -> None:
    release_leases()
    cfg = _cfg(tmp_path / "local")
    files = [_src(tmp_path, f"m{i:04d}.pt", b"m") for i in range(2000)]
    fds_before = len(os.listdir("/proc/self/fd"))
    mapping, report = stage_files(files, cfg)
    fds_after = len(os.listdir("/proc/self/fd"))
    assert report.copied == 2000 and len(mapping) == 2000
    assert leased_count() == 1
    assert fds_after - fds_before <= 4, "fds must scale with sets, not files"
    release_leases()


_RANK = textwrap.dedent(
    """
    import sys, time
    import torch.distributed as dist
    from spectramr.config.schemas.data import DataStagingConfigSchema
    from spectramr.data.staging import barrier_after_staging, open_staging_group
    rank, port, root = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=2)
    cfg = DataStagingConfigSchema(mode="node_local", root=root, barrier_timeout_s=120)
    group = open_staging_group(cfg)
    if rank == 1:
        time.sleep(2.0)  # rank 0 must wait for this rank's data build
    start = time.time()
    barrier_after_staging(cfg, group)
    print(f"rank={rank} waited={time.time() - start:.2f}", flush=True)
    dist.destroy_process_group()
    """
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_two_gloo_ranks_meet_at_the_barrier(tmp_path: Path) -> None:
    port = str(_free_port())
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _RANK, str(rank), port, str(tmp_path / "local")],
            stdout=subprocess.PIPE,
            text=True,
        )
        for rank in (0, 1)
    ]
    outputs = [p.communicate(timeout=180)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs)
    waited = {int(o.split("rank=")[1].split()[0]): float(o.split("waited=")[1]) for o in outputs}
    assert waited[0] >= 1.0, "rank 0 passed the barrier before rank 1 arrived"


def test_provenance_carries_every_knob_and_each_call_report(tmp_path: Path) -> None:
    from spectramr.data.staging import clear_recorded_reports, staging_provenance

    clear_recorded_reports()
    cfg = _cfg(tmp_path / "local", evict_min_age_hours=2.0)
    stage_files([_src(tmp_path, "p.pt", b"p")], cfg)
    release_leases()
    stamp = staging_provenance(cfg)
    assert stamp["when_full"] == "evict" and stamp["evict_min_age_hours"] == 2.0
    assert (
        stamp["barrier_timeout_s"] == 7200.0 and stamp["when_full_after_evict"] == "read_in_place"
    )
    (report,) = stamp["reports"]
    assert report["copied"] == 1 and report["versioned"] == 1
    clear_recorded_reports()
