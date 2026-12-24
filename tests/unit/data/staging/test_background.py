"""``data.staging.when: during``: copies made while a pass reads never change a value or stop a run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from spectramr.config.schemas.data import DataStagingConfigSchema
from spectramr.core import native_extension
from spectramr.data.staging import (
    StagingNoSpaceError,
    background,
    copier,
    recorded_reports,
    room,
    routes,
    staging_provenance,
)
from spectramr.data.staging.dirs import stage_roots
from tests.unit.data.staging._fakes import FakeNative, _cfg, _files, _pass, _wait


def test_before_is_the_default_and_an_unknown_value_is_refused() -> None:
    assert DataStagingConfigSchema().when == "before"
    with pytest.raises(ValueError, match="when"):
        DataStagingConfigSchema(when="later")


def test_records_keep_their_source_paths_and_nothing_is_copied_before_a_pass(
    tmp_path: Path, native: FakeNative
) -> None:
    files = _files(tmp_path)
    recs = [{"primary_path": str(p)} for p in files]
    (out,) = routes.stage_records(_cfg(tmp_path / "l"), "m4raw", recs)
    assert out == recs
    assert background.snapshot()["pending"] == 5 and native.registered == []


def test_copies_follow_the_pass_then_take_the_rest(tmp_path: Path, native: FakeNative) -> None:
    files = _files(tmp_path)
    background.enqueue(_cfg(tmp_path / "l"), files)
    _pass(files, [3, 1, 3, 4])
    got = _wait()
    assert [Path(s).stem for s, _ in native.registered] == ["f3", "f1", "f4", "f0", "f2"]
    assert (got["copied"], got["failed"]) == (5, 0)
    assert got["bytes_copied"] == sum(p.stat().st_size for p in files)
    for source, copy in native.registered:
        assert Path(copy).read_bytes() == Path(source).read_bytes()


def test_the_loader_reports_its_own_order(monkeypatch) -> None:
    from spectramr.data.plane.loader import SubjectsLoader

    seen = []
    monkeypatch.setattr(background, "note_pass", lambda _ds, batches: seen.append(batches))
    loader = SubjectsLoader([10, 11, 12, 13], batch_size=2, shuffle=True, collate_fn=list)
    served = [[v - 10 for v in batch] for batch in loader]
    assert seen == [served]


def test_a_resumed_pass_reports_only_what_is_left(monkeypatch) -> None:
    from spectramr.data.plane.loader import SubjectsLoader

    seen = []
    monkeypatch.setattr(background, "note_pass", lambda _ds, batches: seen.append(batches))
    loader = SubjectsLoader(list(range(8)), batch_size=2, shuffle=True, collate_fn=list)
    whole = list(loader)
    loader.set_epoch(0)
    loader.sampler.skip_next_epoch(4)
    assert list(loader) == whole[2:] == seen[1]


def test_a_source_changed_after_the_build_is_left_alone(
    tmp_path: Path, native: FakeNative, caplog
) -> None:
    files = _files(tmp_path)
    background.enqueue(_cfg(tmp_path / "l"), files)
    np.save(files[2], np.zeros((9, 9)))
    with caplog.at_level("WARNING"):
        _pass(files, [2, 0])
        got = _wait()
    assert (got["copied"], got["failed"]) == (4, 1)
    assert str(files[2]) not in dict(native.registered)
    warned = [r.message for r in caplog.records if "stay on the shared" in r.message]
    assert len(warned) == 1 and "1 of 5" in warned[0]


def test_a_disk_that_fills_up_leaves_the_rest_with_one_warning(
    tmp_path: Path, native: FakeNative, monkeypatch, caplog
) -> None:
    files = _files(tmp_path)
    background.enqueue(_cfg(tmp_path / "l"), files)
    left = iter([10**9, 10**9] + [0] * 9)
    monkeypatch.setattr(room, "free_bytes", lambda _stage: next(left))
    with caplog.at_level("WARNING"):
        _pass(files, [0, 1, 2, 3, 4])
        got = _wait()
    assert (got["copied"], got["failed"], got["pending"]) == (2, 3, 0)
    assert len([r for r in caplog.records if "stay on the shared" in r.message]) == 1


def test_a_set_over_the_jobs_memory_follows_when_full(
    tmp_path: Path, native: FakeNative, monkeypatch, caplog
) -> None:
    files = _files(tmp_path)
    monkeypatch.setattr(room, "job_left", lambda _stage: 10)
    with pytest.raises(StagingNoSpaceError):
        background.enqueue(_cfg(tmp_path / "l"), files)
    with caplog.at_level("WARNING"):
        background.enqueue(_cfg(tmp_path / "l", when_full="read_in_place"), files)
    assert "in place" in caplog.text and background.snapshot() is None
    assert recorded_reports()[-1].in_place


def test_close_stops_in_the_middle_of_a_file_and_leaves_no_partial(
    tmp_path: Path, native: FakeNative, monkeypatch
) -> None:
    big = tmp_path / "big.bin"
    big.write_bytes(bytes(1 << 20))
    monkeypatch.setattr(copier, "_PIECE", 16)
    background.enqueue(_cfg(tmp_path / "l"), [big])
    _pass([big], [0])
    while not list((tmp_path / "l").rglob("*.partial.*")):
        time.sleep(0.001)
    done = background.close()
    assert (done["copied"], done["failed"], done["pending"]) == (0, 0, 1)
    assert native.registered == []
    assert not list((tmp_path / "l").rglob("big.bin*"))
    assert background.snapshot() is None


def test_a_second_run_reuses_the_copies(tmp_path: Path, native: FakeNative) -> None:
    files = _files(tmp_path)
    for want in ("copied", "reused"):
        background.enqueue(_cfg(tmp_path / "l"), files)
        _pass(files, [4])
        assert _wait()[want] == 5
        background.close()


def test_provenance_names_the_copies_and_the_trees_copied_before(
    tmp_path: Path, native: FakeNative, caplog
) -> None:
    files, cfg = _files(tmp_path), _cfg(tmp_path / "l")
    background.enqueue(cfg, files)
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps" / "a.pt").write_bytes(b"x")
    with caplog.at_level("INFO"):
        (root,) = stage_roots(cfg, "m4raw", [tmp_path / "maps"])
    assert Path(root, "a.pt").read_bytes() == b"x" and "before the first batch" in caplog.text
    _pass(files, [0])
    _wait()
    stamp = json.loads(json.dumps(staging_provenance(cfg)))
    assert stamp["when"] == "during" and stamp["background"]["copied"] == 5
    assert stamp["background"]["seconds"] is not None
    assert stamp["copied_before"] == [f"m4raw: the tree under {tmp_path / 'maps'}"]
    assert "background" not in staging_provenance(DataStagingConfigSchema())


def test_two_processes_share_one_stage(tmp_path: Path) -> None:
    files = _files(tmp_path, 40)
    code = textwrap.dedent("""
        import json, sys
        from pathlib import Path
        from tests.unit.data.staging import test_background as t
        native = t.FakeNative(); t.copier._native = lambda: native
        root, files = Path(sys.argv[1]), [Path(p) for p in json.loads(sys.argv[2])]
        t.background.enqueue(t._cfg(root), files)
        t._pass(files, list(range(40))[:: int(sys.argv[3])])
        got = t._wait()
        print(json.dumps([got["copied"], got["reused"], got["failed"], len(native.registered)]))
    """)
    repo = Path(__file__).resolve().parents[4]
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(repo), *sys.path])}
    argv = [sys.executable, "-c", code, str(tmp_path / "l"), json.dumps([str(f) for f in files])]
    runs = [
        subprocess.Popen([*argv, step], stdout=subprocess.PIPE, text=True, env=env, cwd=repo)
        for step in ("1", "-1")
    ]
    out = [json.loads(r.communicate(timeout=120)[0].splitlines()[-1]) for r in runs]
    assert sum(o[0] for o in out) == 40  # each file copied once, by either
    assert all(o[2] == 0 and o[3] == 40 for o in out)  # and served from the copy in both


def _real() -> bool:
    try:
        return hasattr(native_extension.extension_for("test", ()), "staged_register")
    except ImportError:
        return False


@pytest.mark.skipif(not _real(), reason="needs a spectramr_io release with staged copies")
def test_values_are_the_same_before_during_and_after_the_switch(tmp_path: Path) -> None:
    import spectramr_io

    files = _files(tmp_path)
    native = copier._native()

    def read() -> list[bytes]:
        return [np.asarray(spectramr_io.load(str(p)).array).tobytes() for p in files]

    in_place, served = read(), dict(native.staged_stats())["served"]
    time.sleep(2.1)  # spectramr_io refuses a copy of a file changed in the last 2 s
    background.enqueue(_cfg(tmp_path / "l"), files)
    background.note_pass(object(), [])
    _wait()
    assert read() == in_place
    assert dict(native.staged_stats())["served"] == served + 5
    for copy in (tmp_path / "l").rglob("f1.npy"):
        copy.unlink()
    np.save(files[2], np.full((8, 8), 99, dtype=np.float32))
    after = read()
    assert after[:2] == in_place[:2] and after[3:] == in_place[3:]
    assert np.frombuffer(after[2], np.float32).max() == 99
    counts = dict(native.staged_stats())
    assert counts["vanished"] >= 1 and counts["stale"] >= 1


@pytest.mark.parametrize("threads, used", [(1, 1), (8, 2)])
def test_the_copy_threads_are_capped_below_the_loaders_share(
    monkeypatch, threads: int, used: int
) -> None:
    monkeypatch.setattr(copier, "_native", FakeNative)
    assert background.BackgroundStager(threads).snapshot()["threads"] == used


def test_a_quantitative_records_maps_are_queued_with_its_images(
    tmp_path: Path, native: FakeNative
) -> None:
    images, reference, b1 = _files(tmp_path)[:2], *_files(tmp_path)[2:4]
    record = {
        "input_paths": [str(p) for p in images],
        "map_paths": {"t1": str(reference), "b1": str(b1)},
    }
    (out,) = routes.stage_records(_cfg(tmp_path / "l"), "quantitative", [record])
    assert out == [record] and background.snapshot()["pending"] == 4
