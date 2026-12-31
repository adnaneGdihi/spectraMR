"""Folders of slices and loose files staged by one call."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.data.staging.folders import files_of, stage_sources


def _cfg(tmp_path):
    return SimpleNamespace(
        mode="node_local", when="before", root=str(tmp_path / "stage"), min_free_gb=0.0,
        when_full="raise", threads=2, max_tree_gb=200.0,
    )  # fmt: skip


def _folder(tmp_path, name: str, files: int = 3):
    folder = tmp_path / name
    folder.mkdir(parents=True)
    for n in range(files):
        (folder / f"{n}.dcm").write_bytes(name.encode() + bytes([n]))
    return folder


def test_a_folder_is_copied_whole_beside_the_loose_files(tmp_path):
    folder, file = _folder(tmp_path, "s/T1"), tmp_path / "a.nii"
    (folder / "deeper").mkdir()
    file.write_bytes(b"x")
    copies = stage_sources(_cfg(tmp_path), [folder, file, str(folder)])
    assert set(copies) == {folder, file} and copies[file].read_bytes() == b"x"
    held = {f.name: f.read_bytes() for f in copies[folder].iterdir()}
    assert held == {f"{n}.dcm": b"s/T1" + bytes([n]) for n in range(3)}
    assert tmp_path / "stage" in copies[folder].parents


def test_a_changed_folder_gets_a_new_copy_and_an_unchanged_one_is_reused(tmp_path):
    folder, cfg = _folder(tmp_path, "T1"), _cfg(tmp_path)
    first = stage_sources(cfg, [folder])[folder]
    assert stage_sources(cfg, [folder])[folder] == first
    (folder / "3.dcm").write_bytes(b"new")
    second = stage_sources(cfg, [folder])[folder]
    assert second != first and len(list(second.iterdir())) == 4 and len(list(first.iterdir())) == 3


def test_an_empty_folder_and_a_missing_file_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="holds no file"):
        files_of([_folder(tmp_path, "T1", 0)])
    with pytest.raises(FileNotFoundError):
        stage_sources(_cfg(tmp_path), [tmp_path / "gone.nii"])
