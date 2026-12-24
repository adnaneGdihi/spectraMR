"""What the default collate delivers, pinned before it reads ``Item.links``: per key, the batch is
a plain walk of the samples (key order, types, dtypes, shapes, bytes) on each route a batch
takes: Python subjects through ``plane_collate``, a dataset's items through the loader's fetch,
and a stock dataset's lifted items through the Rust item pass."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tests.utils import h5_fixture as h5fx

plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from spectramr.data.plane._native import native  # noqa: E402
from spectramr.data.plane.datasets import universal  # noqa: E402

S, C, H, W = 3, 2, 8, 6


def fastmri_files(tmp_path, n: int = 2) -> list[str]:
    out = []
    for i in range(n):
        g = np.random.default_rng(i)
        k = g.standard_normal((S, C, H, W)) + 1j * g.standard_normal((S, C, H, W))
        path = tmp_path / f"file_brain_AXT2_{i}.h5"
        with h5fx.File(path, "w") as f:
            f["kspace"] = k.astype(np.complex64)
        out.append(str(path))
    return out


def fastmri_dataset(paths: list[str]):
    """The perf baseline's fastMRI family: slice records, coil mode ``none``."""
    records = [
        {"primary_path": p, "file_id": Path(p).stem, "contrast": "T2", "slice_index": s}
        for p in paths
        for s in range(S)
    ]
    return universal.UniversalMRIDataset(
        records, coil_processing_mode="none", contrast_map={"T2": 0}, load_sensitivity=False
    )


def reference(values: list):
    """The batch value of one field, walked in Python as ``plane_collate`` documents it."""
    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.stack(values)
    if isinstance(first, np.ndarray):
        return torch.stack([torch.from_numpy(np.ascontiguousarray(v)) for v in values]).numpy()
    if isinstance(first, dict):
        return {k: reference([v[k] for v in values]) for k in first}
    if isinstance(first, (bool, int, float)):
        return torch.tensor(values)
    return list(values)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8)


def assert_same(got, want, where: str = "batch") -> None:
    assert type(got) is type(want) or (isinstance(got, dict) and isinstance(want, dict)), where
    if isinstance(want, torch.Tensor):
        assert (got.dtype, tuple(got.shape)) == (want.dtype, tuple(want.shape)), where
        assert torch.equal(_bits(got), _bits(want)), where
    elif isinstance(want, np.ndarray):
        assert (got.dtype, got.shape) == (want.dtype, want.shape), where
        assert got.tobytes() == want.tobytes(), where
    elif isinstance(want, dict):
        assert list(got) == list(want), where
        for k in want:
            assert_same(got[k], want[k], f"{where}[{k!r}]")
    elif isinstance(want, list):
        assert len(got) == len(want), where
        for n, (g, w) in enumerate(zip(got, want, strict=True)):
            assert_same(g, w, f"{where}[{n}]")
    else:
        assert got == want, where


def batches(loader):
    with plane.draw_scope("collate-characterisation", seed=1):
        return list(loader)


def test_python_subjects_collate_to_the_walk_of_their_fields():
    g = torch.Generator().manual_seed(0)
    subjects = []
    for n in range(3):
        t = torch.randn(1, 4, 5, 2, generator=g)
        subjects.append(
            plane.Subject(
                image=plane.ScalarImage(tensor=t),
                same=plane.ScalarImage(tensor=t),
                label=plane.LabelMap(tensor=(t > 0).float()),
                scale=torch.tensor(float(n)),
                count=n,
                name=f"s{n}",
            )
        )
    assert_same(native.plane_collate(subjects), reference(subjects))


@pytest.mark.parametrize("workers", [0, 2])
def test_dataset_getitem_items_through_the_item_pass_collate_to_the_walk(tmp_path, workers):
    ds = fastmri_dataset(fastmri_files(tmp_path))
    loader = plane.SubjectsLoader(ds, batch_size=3, num_workers=workers)
    got = batches(loader)
    assert len(got) == 2
    for b, batch in enumerate(got):
        assert_same(batch, reference([ds[i] for i in range(3 * b, 3 * b + 3)]))


@pytest.mark.parametrize("workers", [0, 2])
def test_lifted_items_through_the_item_pass_collate_to_the_walk(tmp_path, workers):
    ds = fastmri_dataset(fastmri_files(tmp_path))
    subjects = [ds[i] for i in range(len(ds))]
    loader = plane.SubjectsLoader(plane.SubjectsDataset(subjects), batch_size=3, num_workers=workers)
    got = batches(loader)
    assert len(got) == 2
    for b, batch in enumerate(got):
        assert_same(batch, reference(subjects[3 * b : 3 * b + 3]))
