"""The snapshot overview figure is written by the reporting package."""

from __future__ import annotations

import matplotlib
import pytest
import torch
from PIL import Image

from spectramr.infrastructure.reporting.plotters.snapshot_overview import write_snapshot_overview


def test_overview_is_written_for_more_tiles_than_one_row(tmp_path) -> None:
    tiles = [(f"stage/{i}", torch.rand(8, 8)) for i in range(7)]
    path = tmp_path / "overview.png"
    write_snapshot_overview(tiles, path)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_tiles_of_different_shapes_share_one_figure(tmp_path) -> None:
    tiles = [("tall", torch.rand(16, 4)), ("wide", torch.rand(4, 16))]
    path = tmp_path / "overview.png"
    # A report style another test applied (``savefig.bbox: tight``) would trim the canvas.
    with matplotlib.rc_context({"savefig.bbox": None}):
        write_snapshot_overview(tiles, path)
    with Image.open(path) as im:
        assert im.size == (int(2 * 2.6 * 110), int(2.9 * 110))


def test_no_tiles_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least one tile"):
        write_snapshot_overview([], tmp_path / "overview.png")
