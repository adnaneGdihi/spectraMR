"""``datasets`` goldens of ``MetaEvalCleanRefsDataset`` and ``FMRIBoldSeriesDataset`` over synthetic
files in every precision mode. ``test_golden_ds_owner2.py`` reads the same files through the
owners."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from tests.unit.data.plane._golden_common import error, view
from tests.unit.data.plane._golden_ds_common import MODES, precision, read_all
from tests.unit.data.plane._golden_ds_files import nii


# --- MetaEvalCleanRefsDataset ---------------------------------------------------------------
def me_t(shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float64) * 40).to(dtype)


def me_files() -> dict:
    return {
        "a": me_t((6, 5)),
        "b": me_t((1, 6, 5), torch.float64, 1),
        "c": {"image": me_t((6, 5), torch.float16, 2), "clean": me_t((6, 5), seed=3)},
        "d": {"clean": me_t((1, 4, 3), torch.int16, 4), "x": me_t((2,))},
        "e": {"coil_axis": 2, "y": me_t((6, 5, 3), seed=5)},
        "f": {"image": me_t((3, 6, 5), seed=6), "coil_axis": -3},
        "g": {"image": "not a tensor"},
        "h": [1, 2],
        "i": {"7": me_t((6, 5), torch.int64, 7), "coil_axis": None},
    }


def me_refused() -> list:
    return [
        me_t((3, 6, 5)),
        {"image": me_t((6, 5)), "coil_axis": 1},
        {"image": me_t((6, 5, 4)), "coil_axis": True},
        {"image": me_t((6, 5, 4)), "coil_axis": 3},
        me_t((6, 5), torch.complex64),
    ]


def me_dir(root, files: dict) -> Path:
    for name, value in files.items():
        torch.save(value, Path(root) / f"{name}.pt")
    return Path(root)


# --- FMRIBoldSeriesDataset ------------------------------------------------------------------
BOLD_SERIES = (
    ("a_bold.nii", np.int16, None),
    ("b_bold.nii.gz", np.int16, (0.5, 2.0)),
    ("c_bold.nii", np.float64, None),
    ("d_bold.nii.gz", np.complex64, None),
    ("e_bold.npy", np.float32, None),
    ("f_bold.npy", np.int16, None),
)
BOLD_KW = {"tr_seconds": 2.0, "phase_encode_axis": -1, "target_source": "sibling"}


def bold_write(path, shape, dtype, scale, seed) -> str:
    if str(path).endswith(".npy"):
        g = np.random.default_rng(seed)
        np.save(path, (g.standard_normal(shape) * 40 + 60).astype(dtype))
        return str(path)
    return nii(path, shape, dtype, scale, seed)


def bold_index(root, shape=(6, 5, 4, 3)) -> list[dict]:
    root, out = Path(root), []
    for n, (name, dtype, scale) in enumerate(BOLD_SERIES):
        out.append({"volume": bold_write(root / name, shape, dtype, scale, n)})
        stem, ext = (name[:-7], ".nii.gz") if name.endswith(".gz") else name.rsplit(".", 1)
        ext = ext if ext.startswith(".") else f".{ext}"
        bold_write(root / f"{stem}_target{ext}", shape, dtype, scale, 10 + n)
    return out


# --- the digest cases -----------------------------------------------------------------------
def _meta_eval_clean_refs() -> list:
    from spectramr.data.plane.datasets.meta_eval_clean_refs import MetaEvalCleanRefsDataset as M

    outs = []
    for mode in MODES:
        with tempfile.TemporaryDirectory() as root, precision(mode):
            ds = M(me_dir(root, me_files()), max_subjects=7)
            outs += [len(ds), [view(ds[i]) for i in range(-1, len(ds))]]
    for value in me_refused():
        with tempfile.TemporaryDirectory() as root:
            d = me_dir(root, {"z": value})
            outs.append(error(lambda d=d: M(d)[0]).replace(root, "<tmp>"))
    with tempfile.TemporaryDirectory() as root:
        outs += [error(lambda: M(root, loader=torch.load)).replace(root, "<tmp>"),
                 error(lambda: M(Path(root) / "absent")).replace(root, "<tmp>")]  # fmt: skip
    return outs


def _fmri_bold_series() -> list:
    from spectramr.data.plane.datasets.fmri_bold_series import FMRIBoldSeriesDataset as F

    outs = []
    for mode in MODES:
        with tempfile.TemporaryDirectory() as root, precision(mode):
            ds = F(bold_index(root), **BOLD_KW)
            outs += [read_all(ds, root), len(ds.dry_iter())]
    with tempfile.TemporaryDirectory() as root:
        index = bold_index(root, (6, 5, 4))
        outs += [error(lambda i=i: F(index, **BOLD_KW)[i]).replace(root, "<tmp>") for i in range(6)]
    outs.append(error(lambda: F([], **{**BOLD_KW, "target_source": None})))
    with tempfile.TemporaryDirectory() as root:
        rec = [{"volume": nii(Path(root) / "lone_bold.nii", (6, 5, 4, 3), np.int16, None, 0)}]
        outs.append(error(lambda: F(rec, **BOLD_KW)[0]).replace(root, "<tmp>"))
    return outs


# --- FMRIVolumeDataset ----------------------------------------------------------------------
VOL_FILES = (
    ("a.nii", np.int16, None),
    ("b.nii.gz", np.int16, (0.5, 2.0)),
    ("c.nii", np.float64, None),
    ("d.nii.gz", np.complex64, None),
    ("e.npy", np.float32, None),
    ("f.npy", np.int16, None),
    ("g.npy", np.float64, None),
)
VOL_KW = {"tr_seconds": 2.0, "phase_encode_axis": -1}
VOL_CASES = (
    ((6, 5, 4, 3), None),
    ((6, 5, 4, 1), None),
    ((6, 5, 4), None),
    ((6, 5, 4, 3), (7, 2, 4, 6)),
    ((5, 6, 3, 4), (2, 9, 1, 4)),
)


def vol_root(parent, shape) -> Path:
    root = Path(parent) / "bold"
    (root / "sub").mkdir(parents=True)
    for n, (name, dtype, scale) in enumerate(VOL_FILES):
        bold_write(root / ("sub" if n % 2 else ".") / name, shape, dtype, scale, n)
    return root


def _fmri_volume() -> list:
    from spectramr.data.plane.datasets.fmri_volume import FMRIVolumeDataset as V

    outs = []
    for mode in MODES:
        for shape, target_shape in VOL_CASES:
            with tempfile.TemporaryDirectory() as parent, precision(mode):
                ds = V(vol_root(parent, shape), target_shape=target_shape, **VOL_KW)
                files = view([str(f) for f in ds.files], parent)
                outs += [files, [view(ds[i], parent) for i in range(-1, len(ds))]]
    with tempfile.TemporaryDirectory() as root:
        np.save(Path(root) / "z.npy", np.ones((3, 3, 2, 2), np.complex64))
        outs.append(error(lambda: V(root)[0]).replace(root, "<tmp>"))
    with tempfile.TemporaryDirectory() as root:
        np.save(Path(root) / "flat.npy", np.ones((4, 4, 4), np.float32))
        ds = V(root, target_shape=(2, 2, 2, 2))
        outs += [error(lambda: ds[0]).replace(root, "<tmp>"), len(V(Path(root) / "absent"))]
    return outs


CASES = {
    "meta_eval_clean_refs": _meta_eval_clean_refs,
    "fmri_bold_series": _fmri_bold_series,
    "fmri_volume": _fmri_volume,
}
