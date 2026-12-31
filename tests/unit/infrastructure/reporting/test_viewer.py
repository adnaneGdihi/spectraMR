"""The viewer command lines, against a stand-in executable."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.reporting.viewer import open_volumes, viewer_command


@pytest.fixture()
def volumes(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("image.nii.gz", "heat.nii.gz", "seg.nii.gz")]
    for path in paths:
        path.write_bytes(b"")
    tool = tmp_path / "bin" / "fsleyes"
    tool.parent.mkdir()
    tool.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {tmp_path}/argv\n')
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tool.parent))
    return paths


def test_the_installed_viewer_receives_image_overlay_and_labels(volumes, tmp_path) -> None:
    image, heat, seg = volumes
    assert open_volumes(image, overlays=[heat], segmentation=seg) == 0
    got = (tmp_path / "argv").read_text().split()
    assert got == [str(image), str(heat), str(seg), "-ot", "label"]


def test_refusals(volumes, tmp_path) -> None:
    image = volumes[0]
    with pytest.raises(ValueError, match="unknown viewer"):
        viewer_command(image, viewer="osirix")
    with pytest.raises(FileNotFoundError, match="PATH"):
        viewer_command(image, viewer="itksnap")
    with pytest.raises(FileNotFoundError, match="volume"):
        viewer_command(tmp_path / "absent.nii")
