"""Parity of the plane ``MetaEvalCleanRefsDataset`` with its owner: per item the same stem and the
same float32 tensor (bitwise), or ``None``, for bare tensors and dicts (``image``, ``clean``, the
first other value, ``coil_axis``) of several dtypes, in every precision mode; the owner's refusals
with the owner's texts; a caller's loader refused by name."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.collation._same import bits

owner_mod = twin(__name__, "spectramr.data.sources.meta_eval_clean_refs")

plane_mod = pytest.importorskip(
    "spectramr.data.plane.datasets.meta_eval_clean_refs", exc_type=ImportError
)


def _t(shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float64) * 40).to(dtype)


FILES = {
    "a": _t((6, 5)),
    "b": _t((1, 6, 5), torch.float64, 1),
    "c": {"image": _t((6, 5), torch.float16, 2), "clean": _t((6, 5), seed=3)},
    "d": {"clean": _t((1, 4, 3), torch.int16, 4), "x": _t((2,))},
    "e": {"coil_axis": 2, "y": _t((6, 5, 3), seed=5)},
    "f": {"image": _t((3, 6, 5), seed=6), "coil_axis": -3},
    "g": {"image": "not a tensor"},
    "h": [1, 2],
    "i": {"7": _t((6, 5), torch.int64, 7), "coil_axis": None},
}


def _dir(tmp_path, files=FILES):
    for name, value in files.items():
        torch.save(value, tmp_path / f"{name}.pt")
    return tmp_path


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
def test_items_match_the_owner(tmp_path, mode):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        root = _dir(tmp_path)
        want = owner_mod.MetaEvalCleanRefsDataset(root, max_subjects=7)
        got = plane_mod.MetaEvalCleanRefsDataset(root, max_subjects=7)
        assert len(got) == len(want) == 7
        for i in range(-1, len(want)):
            w, g = want[i], got[i]
            if w is None:
                assert g is None
                continue
            assert g[0] == w[0]
            assert (g[1].dtype, tuple(g[1].shape)) == (w[1].dtype, tuple(w[1].shape))
            assert torch.equal(bits(g[1]), bits(w[1])), w[0]
    finally:
        configure_precision(PrecisionPlan())


@pytest.mark.parametrize(
    "value",
    [
        _t((3, 6, 5)),
        {"image": _t((6, 5)), "coil_axis": 1},
        {"image": _t((6, 5, 4)), "coil_axis": True},
        {"image": _t((6, 5, 4)), "coil_axis": 3},
        _t((6, 5), torch.complex64),
    ],
)
def test_the_owners_refusals(tmp_path, value):
    root = _dir(tmp_path, {"z": value})
    with pytest.raises(ValueError) as want:
        owner_mod.MetaEvalCleanRefsDataset(root)[0]
    with pytest.raises(ValueError) as got:
        plane_mod.MetaEvalCleanRefsDataset(root)[0]
    assert str(got.value) == str(want.value)


def test_a_loader_a_missing_directory_and_a_corrupt_file(tmp_path):
    with pytest.raises(NotImplementedError, match="loader="):
        plane_mod.MetaEvalCleanRefsDataset(tmp_path, loader=torch.load)
    with pytest.raises(FileNotFoundError, match="Clean-refs directory not found"):
        plane_mod.MetaEvalCleanRefsDataset(tmp_path / "absent")
    (tmp_path / "bad.pt").write_bytes(b"not a torch file")
    with pytest.raises((OSError, ValueError, NotImplementedError)):
        plane_mod.MetaEvalCleanRefsDataset(tmp_path)[0]
