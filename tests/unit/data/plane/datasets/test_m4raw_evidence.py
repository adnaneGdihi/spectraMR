"""Evidence for the plane ``M4RawRepetitionDataset`` beyond item parity: a slice record reads only
its own slices, a split over the index keeps every subject on one side, and Rust-built subjects
batch identically through a plane chain and the loader as subjects rebuilt in Python."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spectramr.data.splits.resolve import identity_column, split_by_strategy
from spectramr.data.splits.strategy_table import random_strategy
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.utils import h5_fixture as h5fx

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)

GROUPS = {("1001", "T1"): 3, ("1001", "FLAIR"): 3, ("1002", "T2"): 3, ("1003", "T1"): 3}


def _write(root: Path, s: int, c: int, h: int, w: int) -> list[Path]:
    g = np.random.default_rng(0)
    out = []
    for (patient, contrast), reps in GROUPS.items():
        for r in range(1, reps + 1):
            k = (g.standard_normal((s, c, h, w)) + 1j * g.standard_normal((s, c, h, w))).astype(
                np.complex64
            )
            path = root / f"{patient}_{contrast}{r:02d}.h5"
            with h5fx.File(path, "w") as f:
                f["kspace"] = k
            out.append(path)
    return out


def _rchar() -> int:
    with open("/proc/self/io") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("rchar"))


def test_a_slice_record_reads_at_most_twice_its_own_bytes(tmp_path):
    s, c, h, w = 8, 4, 64, 64
    files = _write(tmp_path, s, c, h, w)
    ds = plane_mod.M4RawRepetitionDataset(
        files, single_contrast=True, slice_level_records=True, coil_processing_mode="none"
    )
    own = 3 * c * h * w * 8
    for i in (0, s - 1, s + 3):
        before = _rchar()
        ds[i]
        read = _rchar() - before
        assert read <= 2 * own, (i, read, own)


def test_a_grouped_split_keeps_each_subject_on_one_side(tmp_path):
    files = _write(tmp_path, 2, 2, 4, 4)
    ds = plane_mod.M4RawRepetitionDataset(files, single_contrast=True, slice_level_records=True)
    subjects = [ds[i]["subject_id"] for i in range(len(ds))]
    assert [g for g, _ in ds._core.groups()] == list(dict.fromkeys(subjects))
    items = list(range(len(ds)))
    columns = {"subject_id": identity_column(items, lambda i: subjects[i])}
    train, val, _, _ = split_by_strategy(items, columns, random_strategy(0.34), 0, naming="release")
    assert train and val
    assert not {subjects[i] for i in train} & {subjects[i] for i in val}


def test_rust_built_subjects_run_through_a_plane_chain_and_the_loader(tmp_path):
    from spectramr.data import plane as P

    files = _write(tmp_path, 4, 2, 8, 6)
    kw = {"single_contrast": True, "slice_level_records": True, "coil_processing_mode": "flatten"}
    chain = P.Compose([P.Flip(axes=(1,)), P.CropOrPad((4, 4, 1))])
    ours = plane_mod.M4RawRepetitionDataset(files, transform=chain, **kw)
    raw = plane_mod.M4RawRepetitionDataset(files, **kw)
    rebuilt = []
    for i in range(len(raw)):
        new: dict[int, Any] = {}
        fields = {}
        for k, v in raw[i].items():
            if hasattr(v, "affine"):
                v = new.setdefault(id(v), P.ScalarImage(tensor=v.data, affine=v.affine))
            fields[k] = v
        rebuilt.append(P.Subject(**fields))
    theirs = P.SubjectsDataset(rebuilt, transform=chain)
    for workers in (0, 2):
        a = list(P.SubjectsLoader(ours, batch_size=3, num_workers=workers))
        b = list(P.SubjectsLoader(theirs, batch_size=3, num_workers=workers))
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same_batch(x, y)
