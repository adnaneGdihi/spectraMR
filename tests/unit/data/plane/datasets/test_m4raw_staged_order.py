"""The plane ``M4RawRepetitionDataset`` serves the same item with node-local staging on and off.

Rust takes each group's links in the order Python's ``group_by_repetition`` gives them and serves
``links[0]`` as the input, so the order is decided once, in ``m4raw_identity.order_repetitions``.
The staged layout (``@<mtime_ns>-<size>/`` parents, size order the reverse of name order) is the
one that made the served input follow file size.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data.staging.layout import dest_path
from tests.unit.data.plane.collation._same import bits
from tests.utils import h5_fixture as h5fx

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)

_MTIME = 1685470794000000000
_SIZES = {
    "2022061304_T101.h5": 12556650,
    "2022061304_T102.h5": 12555012,
    "2022061304_T103.h5": 12554840,
}


def _write(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(seed)
    shape = (2, 3, 8, 6)
    k = (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)
    with h5fx.File(path, "w") as f:
        f["kspace"] = k


def _served(files: list[Path]) -> tuple[list[str], dict[str, torch.Tensor], str]:
    ds = plane_mod.M4RawRepetitionDataset(
        files, single_contrast=True, coil_processing_mode="none", use_repetitions=True
    )
    item = ds[0]
    tensors = {}
    for key in list(item.keys()):
        value = getattr(item[key], "data", item[key])
        if isinstance(value, torch.Tensor):
            tensors[key] = value
    return [Path(p).name for p in ds.index[0]["paths"]], tensors, str(item["file_id"])


def test_staging_on_and_off_serve_the_same_plane_item(tmp_path) -> None:
    flat = [tmp_path / "src" / n for n in _SIZES]
    staged = [dest_path(tmp_path / "stage", p, f"{_MTIME}-{_SIZES[p.name]}") for p in flat]
    assert [p.name for p in sorted(staged)] == sorted(_SIZES)[::-1]
    for seed, (a, b) in enumerate(zip(flat, staged, strict=True), start=1):
        _write(a, seed)
        _write(b, seed)

    off_order, off, off_id = _served(flat)
    on_order, on, on_id = _served(staged)
    assert off_order == on_order == sorted(_SIZES)
    assert off_id == on_id == "2022061304_T101"
    assert sorted(off) == sorted(on)
    for key in off:
        assert torch.equal(bits(off[key]), bits(on[key])), key
