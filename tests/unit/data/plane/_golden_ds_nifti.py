"""``datasets`` goldens of three NIfTI-backed sources with no open branch: ``FieldRefDataset``,
``OracleBssfpDataset`` and ``CorticalSurfaceDataset``, over synthetic files in every precision
mode. ``test_golden_ds_owner2.py`` reads the same files through the owners."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import numpy as np

from tests.unit.data.plane._golden_common import error, view
from tests.unit.data.plane._golden_ds_common import MODES, precision, read_all
from tests.unit.data.plane._golden_ds_files import NII_FILES, nii

# --- FieldRefDataset ------------------------------------------------------------------------
FR_NAMES = (
    "a_T1.nii",
    "b_T2.nii.gz",
    "c_T1.nii",
    "d_T2.nii.gz",
    "e_T1.nii",
    "f_T2.nii",
    "g_T1.nii",
)
FR_MAPS = (("b0.nii", None), (None, "b1.nii.gz"), ("b0.nii", "b1.nii.gz"))


def fr_tree(root, b0, b1) -> list[dict]:
    root = Path(root)
    for n, (name, (shape, dtype, scale)) in enumerate(zip(FR_NAMES, NII_FILES, strict=True)):
        nii(root / f"anat_{name}", shape, dtype, scale, n)
    nii(root / "b0.nii", (6, 5, 4), np.float32, None, 30)
    nii(root / "b1.nii.gz", (6, 5, 4), np.int16, (0.01, 0.0), 31)
    return [{"target": str(root / f"anat_{name}"), "b0_map": b0 and str(root / b0),
             "b1_map": b1 and str(root / b1)} for name in FR_NAMES]  # fmt: skip


# --- OracleBssfpDataset ---------------------------------------------------------------------
OB_STACKS = (
    ("a.nii", (6, 5, 4), np.float32, None),
    ("b.nii.gz", (6, 5, 6), np.int16, (0.5, 2.0)),
    ("c.nii", (6, 5, 4), np.uint8, None),
    ("d.nii", (6, 5, 2), np.complex64, None),
    ("e.nii.gz", (6, 5, 4), np.float64, None),
)
OB_B0 = ((6, 5), (6, 5, 1), (6, 5, 3))
OB_BAD = ((6, 5, 3), (6, 5), (6, 5, 2, 2), (6, 5, 1, 4))


def ob_tree(root, b0_shape=(6, 5)) -> list[dict]:
    root = Path(root)
    for n, (name, shape, dtype, scale) in enumerate(OB_STACKS):
        nii(root / f"stack_{name}", shape, dtype, scale, n)
    nii(root / "b0.nii", b0_shape, np.float32, None, 30)
    return [
        {"stack": str(root / f"stack_{s[0]}"), "b0_map": str(root / "b0.nii")} for s in OB_STACKS
    ]


def ob_bad(root, shape) -> list[dict]:
    nii(Path(root) / "stack_x.nii", shape, np.float32, None, 0)
    nii(Path(root) / "b0.nii", (6, 5), np.float32, None, 1)
    return [{"stack": str(Path(root) / "stack_x.nii"), "b0_map": str(Path(root) / "b0.nii")}]


# --- CorticalSurfaceDataset -----------------------------------------------------------------
CS_SHAPE = (6, 5, 4, 3)
CS_SUFFIXES = ("_cortex_flatten.npy", "_grid.npy")
CS_REFUSED = (".curv",)


def cs_root(parent, suffix: str) -> Path:
    root = Path(parent) / "bold"
    root.mkdir()
    g = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nii(root / "a.nii.gz", CS_SHAPE, np.int16, None, 1)
        nii(root / "b.nii", CS_SHAPE, np.float64, None, 2)
    np.save(root / "c.npy", (g.standard_normal(CS_SHAPE) * 9).astype(np.float32))
    np.save(root / f"a{suffix}", (g.standard_normal((32, 32, 2)) * 5).astype(np.float64))
    np.save(root / f"c{suffix}", g.integers(-50, 50, (16, 16)).astype(np.int16))
    return root


# --- the digest cases -----------------------------------------------------------------------
def _field_ref() -> list:
    from spectramr.data.plane.datasets.field_ref import FieldRefDataset as R

    outs = []
    for mode in MODES:
        for b0, b1 in FR_MAPS:
            with tempfile.TemporaryDirectory() as root, precision(mode):
                ds = R(fr_tree(root, b0, b1))
                outs += [read_all(ds, root), len(ds.dry_iter())]
    rec = [{"target": "/x/a.nii", "b0_map": "/x/b0.mha", "b1_map": None}]
    outs.append(error(lambda: R(rec)))
    return outs


def _oracle_bssfp() -> list:
    from spectramr.data.plane.datasets.oracle_bssfp import OracleBssfpDataset as O

    outs = []
    for mode in MODES:
        for b0 in OB_B0:
            with tempfile.TemporaryDirectory() as root, precision(mode):
                ds = O(ob_tree(root, b0))
                outs += [read_all(ds, root), len(ds.dry_iter())]
    for shape in OB_BAD:
        with tempfile.TemporaryDirectory() as root:
            records = ob_bad(root, shape)
            outs.append(error(lambda r=records: O(r)[0]).replace(root, "<tmp>"))
    outs.append(error(lambda: O([{"stack": "/x/a.nii", "b0_map": "/x/b0.mha"}])))
    return outs


def _cortical_surface() -> list:
    from spectramr.data.plane.datasets.cortical_surface import CorticalSurfaceDataset as C

    outs = []
    for mode in MODES:
        for suffix in CS_SUFFIXES:
            with tempfile.TemporaryDirectory() as parent, precision(mode):
                ds = C(cs_root(parent, suffix), grid_suffix=suffix)
                files = view([str(f) for f in ds.volume_ds.files], parent)
                outs += [files, [view(ds[i], parent) for i in range(len(ds))]]
    for kind in CS_REFUSED:
        with tempfile.TemporaryDirectory() as parent:
            root = cs_root(parent, "_grid.npy")
            (root / f"b_cortex_flatten{kind}").write_bytes(b"x")
            outs.append(error(lambda r=root: C(r)).replace(parent, "<tmp>"))
    with tempfile.TemporaryDirectory() as parent:
        root = cs_root(parent, "_grid.npy")
        (root / "b_grid.npy").write_bytes(b"not an npy")
        ds = C(root, grid_suffix="_grid.npy")
        k = ds.volume_ds.files.index(root / "b.nii")
        outs.append(error(lambda: ds[k]).replace(parent, "<tmp>"))
    return outs


CASES = {
    "field_ref": _field_ref,
    "oracle_bssfp": _oracle_bssfp,
    "cortical_surface": _cortical_surface,
}
