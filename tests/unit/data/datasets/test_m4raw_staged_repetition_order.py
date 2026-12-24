"""Node-local staging must not reorder the repetitions of an M4Raw group.

Staging copies each file to ``<stage>/<abs parent>/@<mtime_ns>-<size>/<name>``
(``staging/layout.py::dest_path``). The released tree shares one mtime, so a
full-path sort orders a staged group by file size: ``paths[0]``, the served
input repetition, became whichever file was smallest. The planted layout below
makes size order ``T103, T102, T101`` while name order is ``T101, T102, T103``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from spectramr.data.index.m4raw_identity import group_by_repetition, order_repetitions
from spectramr.data.index.m4raw_repetition_groups import discover_repetition_groups
from spectramr.data.m4raw.coil_maps import group_repetition_files
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.data.staging.layout import dest_path
from tests.utils import h5_fixture as h5fx

_MTIME = 1685470794000000000
#: Size order (T103 < T102 < T101) is the reverse of name order, as on the released tree.
_SIZES = {
    "2022061304_T101.h5": 12556650,
    "2022061304_T102.h5": 12555012,
    "2022061304_T103.h5": 12554840,
}
_NAME_ORDER = sorted(_SIZES)


def _staged(stage: Path, source_dir: Path) -> list[Path]:
    return [dest_path(stage, source_dir / n, f"{_MTIME}-{_SIZES[n]}") for n in _SIZES]


def _write(path: Path, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ksp = np.full((1, 2, 8, 8), value + 1j * value, dtype=np.complex64)
    with h5fx.File(str(path), "w") as f:
        f.create_dataset("kspace", data=ksp)


def test_the_planted_layout_is_out_of_name_order_by_full_path(tmp_path) -> None:
    staged = _staged(tmp_path / "stage", tmp_path / "src")
    assert [p.name for p in sorted(staged)] == _NAME_ORDER[::-1]


def test_the_group_comes_back_in_name_order(tmp_path) -> None:
    staged = _staged(tmp_path / "stage", tmp_path / "src")
    assert [p.name for p in order_repetitions(staged)] == _NAME_ORDER
    assert [Path(p).name for p in order_repetitions([str(p) for p in staged])] == _NAME_ORDER
    (group,) = group_by_repetition(staged)
    assert [p.name for p in group] == _NAME_ORDER


def test_the_coil_map_grouping_and_discovery_agree(tmp_path) -> None:
    stage = tmp_path / "stage"
    staged = _staged(stage, tmp_path / "src")
    for p in staged:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    ((_, maps_group),) = group_repetition_files(staged).items()
    assert [p.name for p in maps_group] == _NAME_ORDER
    (found,) = discover_repetition_groups(stage)
    assert [p.name for p in found] == _NAME_ORDER


def _items(files: list[Path]) -> tuple[str, dict[str, torch.Tensor]]:
    ds = M4RawRepetitionDataset(
        h5_files=files, single_contrast=True, coil_processing_mode="none", use_repetitions=True
    )
    assert len(ds) == 1
    subject = ds[0]
    tensors = {}
    for key in subject:
        value = getattr(subject[key], "data", subject[key])
        if isinstance(value, torch.Tensor):
            tensors[key] = value
    return str(subject["file_id"]), tensors


def test_staging_on_and_off_serve_the_same_item(tmp_path) -> None:
    """Each repetition holds its own constant, so a reordered group changes the input."""
    flat_dir = tmp_path / "src"
    flat = [flat_dir / n for n in _SIZES]
    staged = _staged(tmp_path / "stage", flat_dir)
    for value, (a, b) in enumerate(zip(flat, staged, strict=True), start=1):
        _write(a, float(value))
        _write(b, float(value))

    off_id, off = _items(flat)
    on_id, on = _items(staged)
    assert off_id == on_id == "2022061304_T101"
    assert sorted(off) == sorted(on)
    for key in off:
        assert torch.equal(off[key], on[key]), key
