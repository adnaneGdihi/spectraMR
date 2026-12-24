"""The copy threads against changed sources, what they record, and the order they follow."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spectramr.data.staging import (
    background,
    copier,
    stage_files,
    stage_tree,
)
from tests.unit.data.staging._fakes import (
    FakeIndex,
    FakeNative,
    _before,
    _cfg,
    _files,
    _pass,
    _wait,
)


def _replace_keeping_mtime(path: Path, fill: float) -> None:
    """What ``cp -p``, ``rsync -a`` and ``tar`` leave: new bytes, same size, same mtime."""
    st, new = path.stat(), path.with_name("new.npy")
    np.save(new, np.full((8, 8), fill, dtype=np.float32))
    os.utime(new, ns=(st.st_mtime_ns, st.st_mtime_ns))
    time.sleep(0.02)  # a later clock tick, as for any later replacement
    os.replace(new, path)
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (st.st_size, st.st_mtime_ns)


# --- reuse


def test_a_replacement_with_the_same_size_and_mtime_is_not_served_from_the_old_copy(
    tmp_path: Path, native: FakeNative
) -> None:
    files, cfg = _files(tmp_path, 1), _cfg(tmp_path / "l")
    background.enqueue(cfg, files)
    _pass(files, [0])
    _wait()
    background.close()
    _replace_keeping_mtime(files[0], 77)
    background.enqueue(cfg, files)
    _pass(files, [0])
    assert _wait()["copied"] == 1
    assert np.load(native.registered[-1][1]).max() == 77


def test_before_does_not_reuse_the_old_copy_either(tmp_path: Path) -> None:
    (src,) = _files(tmp_path, 1)
    cfg = _before(tmp_path / "l")
    stage_files([src], cfg)
    stage_tree(cfg, tmp_path, ["src/f0.npy"])
    _replace_keeping_mtime(src, 77)
    mapping, _ = stage_files([src], cfg)
    tree = Path(stage_tree(cfg, tmp_path, ["src/f0.npy"]))
    assert np.load(mapping[src]).max() == 77
    assert np.load(tree / "src" / "f0.npy").max() == 77


def test_a_source_replaced_during_its_copy_leaves_no_copy(tmp_path: Path, monkeypatch) -> None:
    (src,) = _files(tmp_path, 1)
    real = shutil.copyfile

    def slow(a, b, **kw):
        real(a, b, **kw)
        _replace_keeping_mtime(src, 77)

    monkeypatch.setattr(shutil, "copyfile", slow)
    with pytest.raises(RuntimeError, match="changed while it was copied"):
        stage_files([src], _before(tmp_path / "l"))
    assert not list((tmp_path / "l").rglob("f0.npy*"))


def test_a_copy_that_register_refuses_is_deleted(
    tmp_path: Path, native: FakeNative, monkeypatch
) -> None:
    files = _files(tmp_path, 1)

    def refuse(_source, _at, _identity) -> None:
        raise ValueError("changed while it was copied")

    monkeypatch.setattr(native, "staged_register", refuse)
    background.enqueue(_cfg(tmp_path / "l"), files)
    _pass(files, [0])
    assert _wait()["failed"] == 1
    assert not list((tmp_path / "l").rglob("f0.npy"))
    background.close()
    kept, _ = stage_files(files, _before(tmp_path / "l"))  # as another job would
    background.enqueue(_cfg(tmp_path / "l"), files)
    _pass(files, [0])
    assert _wait()["failed"] == 1 and kept[files[0]].exists()


# --- the record


def test_the_readers_counts_are_this_runs_own(
    tmp_path: Path, native: FakeNative, monkeypatch
) -> None:
    counts = {"entries": 0, "served": 100, "source": 40, "vanished": 3, "stale": 1}
    monkeypatch.setattr(native, "staged_stats", lambda: list(counts.items()))
    files = _files(tmp_path)
    background.enqueue(_cfg(tmp_path / "l"), files)
    counts.update(entries=5, served=107, source=42)
    _pass(files, [0])
    assert _wait()["readers"] == {
        "entries": 5, "served": 7, "source": 2, "vanished": 0, "stale": 0,
    }  # fmt: skip


class Unknown:
    """A dataset the stager cannot map to files."""

    def __len__(self) -> int:
        return 5


def test_a_dataset_with_no_known_order_is_named_once(
    tmp_path: Path, native: FakeNative, caplog
) -> None:
    with caplog.at_level("INFO"):
        for more in ("a", "b"):
            background.enqueue(_cfg(tmp_path / "l"), _files(tmp_path / more))
            background.note_pass(Unknown(), [[1]])
    assert caplog.text.count("Unknown") == 1


def test_a_patch_queue_is_not_named_since_its_subject_loader_gives_the_order(
    tmp_path: Path, native: FakeNative, caplog
) -> None:
    background.enqueue(_cfg(tmp_path / "l"), _files(tmp_path))
    with caplog.at_level("INFO"):
        background.note_pass(SimpleNamespace(_plane_pops_patches=True, _core=object()), [[0]])
    assert "order" not in caplog.text and background.snapshot()["pending"] == 5


def test_the_order_is_followed_through_the_datasets_a_route_wraps(
    tmp_path: Path, native: FakeNative
) -> None:
    from spectramr.data.builders.sfc_conformal_fmri_keys_wrapper import SFCConformalFMRIKeysWrapper
    from spectramr.data.index.recorded_subjects import RecordedSubjectsDataset
    from spectramr.data.plane_spec.queue_guards import KeptSubjects
    from spectramr.data.splits.group_labels import GroupTaggedDataset

    class Base:
        def __init__(self, paths: list[Path]) -> None:
            self._core = FakeIndex(paths)

        def __len__(self) -> int:
            return len(self._core.paths)

    files = _files(tmp_path)
    ds = GroupTaggedDataset(KeptSubjects(Base(files), [4, 2, 0]), {})
    ds = RecordedSubjectsDataset(SFCConformalFMRIKeysWrapper(ds), [{}] * 3)
    background.enqueue(_cfg(tmp_path / "l"), files)
    background.note_pass(ds, [[1], [0]])
    _wait()
    assert [Path(s).stem for s, _ in native.registered][:2] == ["f2", "f4"]


def _slices(paths: list[Path]) -> object:
    """Every slice of ``paths`` through the installed extension's HDF5 dataset."""
    from spectramr.core.native_extension import extension_for
    from spectramr.data import plane
    from spectramr.data.encodings import read_nifti

    class Slices:
        def __init__(self) -> None:
            entries = [(str(p), s, p.stem, [], []) for p in paths for s in range(4)]
            options = [
                ("head.CoilCombineTransform.method", "rss"),
                ("head.CoilCombineTransform.pairing", "slice_interleave"),
                ("precision", "single"), ("compute", None),
            ]  # fmt: skip
            self._core = extension_for("this test").DatasetIndex(
                "universal_fastmri_h5", entries, options
            )

        def __len__(self) -> int:
            return len(self._core)

        def __getitem__(self, i: int):
            return self._core.get(i, plane.ScalarImage, plane.Subject, read_nifti)

    return Slices()


def test_a_real_subject_loader_gives_the_same_batches_while_its_files_are_copied(
    tmp_path: Path,
) -> None:
    if copier.unavailable():
        pytest.skip("needs a spectramr_io release with staged copies")
    h5py = pytest.importorskip("h5py")
    from spectramr.data.plane import SubjectsLoader

    paths = [tmp_path / "src" / f"v{k}.h5" for k in range(6)]
    paths[0].parent.mkdir()
    rng = np.random.default_rng(1)
    for path in paths:
        ksp = rng.normal(size=(4, 2, 16, 16)) + 1j * rng.normal(size=(4, 2, 16, 16))
        with h5py.File(path, "w") as f:
            f["kspace"] = ksp.astype(np.complex64)
    time.sleep(2.1)  # the readers refuse to name a file that changed within the last 2 s

    def one_pass(wait_after: int | None) -> list[bytes]:
        out = []
        loader = SubjectsLoader(_slices(paths), batch_size=2, num_workers=2, shuffle=True)
        for k, batch in enumerate(loader):
            if k == wait_after:
                _wait()
            out.append(
                b"".join(v["data"].numpy().tobytes() for v in batch.values() if isinstance(v, dict))
            )
        return out

    whole = one_pass(None)
    background.enqueue(_cfg(tmp_path / "l"), paths)
    assert one_pass(3) == whole and one_pass(None) == whole
    record = background.snapshot()
    assert (record["copied"], record["failed"]) == (6, 0) and record["readers"]["served"] >= 6
