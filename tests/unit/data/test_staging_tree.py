"""``data.staging.stage_tree``: side-by-side files, one set, one version; plus copy durability checks."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

import pytest

from spectramr.config.schemas.data import DataStagingConfigSchema
from spectramr.data.staging import (
    leased_count,
    open_staging_group,
    release_leases,
    stage_files,
    stage_tree,
)
from spectramr.data.staging.layout import set_files, set_key_of, stage_dir
from spectramr.data.staging.transfer import complete


def _cfg(root: Path, **kw) -> DataStagingConfigSchema:
    kw.setdefault("min_free_gb", 0.0)
    return DataStagingConfigSchema(mode="node_local", root=str(root), **kw)


def _tree(base: Path) -> Path:
    """A root with a header next to its data, in a subdirectory, as a reader expects."""
    root = base / "bart"
    (root / "scan").mkdir(parents=True)
    (root / "scan" / "kspace.cfl").write_bytes(b"data-bytes")
    (root / "scan" / "kspace.hdr").write_bytes(b"hdr")
    return root


def test_side_by_side_files_keep_their_relative_layout(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    cfg = _cfg(tmp_path / "local")
    staged = Path(stage_tree(cfg, root, ["scan/kspace.cfl", "scan/kspace.hdr"]))
    release_leases()
    assert sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()) == [
        "scan/kspace.cfl",
        "scan/kspace.hdr",
    ]
    assert (staged / "scan" / "kspace.cfl").read_bytes() == b"data-bytes"
    assert (staged / "scan" / "kspace.hdr").read_bytes() == b"hdr"
    assert staged.name.startswith("@"), "the tree directory is versioned"


def test_a_tree_is_one_lease_and_a_changed_member_makes_a_new_tree(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    cfg = _cfg(tmp_path / "local")
    release_leases()
    before = leased_count()
    first = Path(stage_tree(cfg, root, ["scan/kspace.cfl", "scan/kspace.hdr"]))
    assert leased_count() == before + 1
    (root / "scan" / "kspace.hdr").write_bytes(b"newer-header")
    second = Path(stage_tree(cfg, root, ["scan/kspace.cfl", "scan/kspace.hdr"]))
    release_leases()
    assert first != second
    assert (first / "scan" / "kspace.hdr").read_bytes() == b"hdr"
    assert (second / "scan" / "kspace.hdr").read_bytes() == b"newer-header"


def test_a_missing_member_is_an_error_not_a_partial_tree(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    with pytest.raises(FileNotFoundError, match="do not exist"):
        stage_tree(_cfg(tmp_path / "local"), root, ["scan/kspace.cfl", "scan/absent.hdr"])


@pytest.mark.parametrize("bad", ["/etc/passwd", "../escape.cfl", ""])
def test_a_member_must_stay_under_the_root(tmp_path: Path, bad: str) -> None:
    root = _tree(tmp_path)
    with pytest.raises(ValueError, match="relative path"):
        stage_tree(_cfg(tmp_path / "local"), root, [bad])


def test_mode_off_returns_the_root_unchanged(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    assert stage_tree(DataStagingConfigSchema(), root, ["scan/kspace.cfl"]) == str(root)


def test_evicting_a_tree_removes_all_of_its_members_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _tree(tmp_path)
    cfg = _cfg(tmp_path / "local", when_full="evict", evict_min_age_hours=0.0)
    release_leases()
    old = Path(stage_tree(cfg, root, ["scan/kspace.cfl", "scan/kspace.hdr"]))
    release_leases()
    members = [old / "scan" / "kspace.cfl", old / "scan" / "kspace.hdr"]
    lease = set_files(stage_dir(cfg), set_key_of(members))[0]
    os.utime(lease, (0.0, 0.0))
    real = shutil.disk_usage
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda p: type(real(p))(real(p).total, real(p).used, 0),
    )
    other = tmp_path / "other.pt"
    other.write_bytes(b"x" * 10)

    _, report = stage_files([other], cfg)
    release_leases()

    assert report.evicted == 1
    assert not (old / "scan" / "kspace.cfl").exists()
    assert not (old / "scan" / "kspace.hdr").exists()


def test_a_copy_with_the_wrong_size_is_copied_again(tmp_path: Path) -> None:
    src = tmp_path / "w.pt"
    src.write_bytes(b"0123456789")
    cfg = _cfg(tmp_path / "local")
    mapping, _ = stage_files([src], cfg)
    release_leases()
    mapping[src].write_bytes(b"short")
    assert not complete(mapping[src], src.stat().st_size)

    mapping, report = stage_files([src], cfg)
    release_leases()

    assert report.copied == 1
    assert mapping[src].read_bytes() == b"0123456789"


def test_the_copy_is_fsynced_before_it_is_renamed_into_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spectramr.data.staging import transfer

    events: list[str] = []
    real_fsync, real_replace = transfer._fsync, os.replace

    def fsync(path: Path) -> None:
        events.append("fsync:partial" if ".partial." in str(path) else "fsync:dir")
        real_fsync(path)

    def replace(src, dst):
        if ".locks" not in str(dst):  # manifests are renamed too; only copies matter here
            events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(transfer, "_fsync", fsync)
    monkeypatch.setattr(transfer.os, "replace", replace)
    src = tmp_path / "d.pt"
    src.write_bytes(b"abc")
    stage_files([src], _cfg(tmp_path / "local"))
    release_leases()
    assert events.index("fsync:partial") < events.index("replace")


def test_barrier_without_a_process_group_is_silent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="spectramr.data.staging.barrier"):
        assert open_staging_group(_cfg(tmp_path / "local")) is None
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
