"""``datasets`` goldens of the file-backed sources with no open branch: ``SliceDataset`` (npy),
``PngPairedDataset`` and ``BidsPairedDataset``, over synthetic files in a temporary directory, in
every precision mode. ``test_golden_ds_owner.py`` reads the same files through the owners."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from tests.unit.data.plane._golden_common import error
from tests.unit.data.plane._golden_ds_common import MODES, item_view, precision, read_all
from tests.utils import nifti_fixture
from tests.utils.pil_oracle import Image

# --- SliceDataset (npy) ---------------------------------------------------------------------
NPY_NAMES = ["sub-0015_FLAIR_slice084", "sub-0002_t1_slice7", "sub-0003_T2w_slicex", "scan_DWI_"]
NPY_DTYPES = (np.float32, np.float64, np.float16, np.int16, np.uint8)
NPY_BAD_SHAPES = ((3, 4, 4), (2, 4), (5,))
NPY_FORTRAN = ("<f4", "<f8", "<i2", "|u1")


def npy_files(root, dtype) -> list[str]:
    g = np.random.default_rng(0)
    out = []
    for n, name in enumerate(NPY_NAMES):
        x = g.standard_normal((2, 6, 5 + n)) * 50
        np.save(Path(root) / f"{name}.npy", x.astype(dtype))
        out.append(str(Path(root) / f"{name}.npy"))
    return out


def npy_kwargs(root, files) -> tuple:
    return ({"data_dir": str(root)}, {"file_list": files[::-1]})


def boom(_):
    raise KeyError("k")


# --- PngPairedDataset -----------------------------------------------------------------------
PNG_KINDS = ("L", "I;16", "RGB", "RGBA", "P")


def png(path, kind: str, seed: int) -> None:
    g = np.random.default_rng(seed)
    if kind == "I;16":
        Image.fromarray(g.integers(0, 65535, (7, 9), dtype=np.uint16)).save(path)
        return
    channels = {"L": 1, "RGB": 3, "RGBA": 4, "P": 1}[kind]
    x = g.integers(0, 256, (7, 9, channels), dtype=np.uint8).squeeze(-1 if channels == 1 else ())
    im = Image.fromarray(x)
    (im.convert("P") if kind == "P" else im).save(path)


def png_tree(root) -> list[dict]:
    """The files and the index records (``input``, ``target``, ``lesion``, ``stem``)."""
    root = Path(root)
    for d in ("A_LRSI", "A_HRSI", "Lesion_map"):
        (root / d).mkdir()
    records = []
    for n, kind in enumerate(PNG_KINDS):
        png(root / "A_LRSI" / f"s{n}.png", kind, n)
        png(root / "A_HRSI" / f"s{n}.png", PNG_KINDS[-1 - n], 10 + n)
        lesion = None
        if n % 2:
            lesion = str(root / "Lesion_map" / f"s{n}.png")
            png(lesion, "L", 20 + n)
        records.append({"input": str(root / "A_LRSI" / f"s{n}.png"),
                        "target": str(root / "A_HRSI" / f"s{n}.png"),
                        "lesion": lesion, "stem": f"s{n}.png"})  # fmt: skip
    png(root / "A_LRSI" / "only_lr.png", "L", 99)
    return records


# --- BidsPairedDataset ----------------------------------------------------------------------
NII_AFFINE = np.diag([0.9, 1.1, 2.0, 1.0])
NII_AFFINE[:3, 3] = [-10.0, 4.0, 2.5]
#: (shape, dtype, scale) of the files the BIDS pairs are written from
NII_FILES = (
    ((6, 5), np.int16, None),
    ((6, 5, 4), np.float32, None),
    ((6, 5, 4, 3), np.uint16, None),
    ((6, 5, 4), np.int16, (2.5, -1.0)),
    ((6, 5, 4), np.uint8, None),
    ((6, 5, 4, 2), np.float64, None),
    ((6, 5, 4), np.complex64, None),
)


def nii(path, shape, dtype, scale, seed, affine=NII_AFFINE) -> str:
    g = np.random.default_rng(seed)
    x = g.standard_normal(shape) * 40 + 60
    if np.dtype(dtype).kind == "c":
        x = x + 1j * g.standard_normal(shape)
    img = nifti_fixture.Nifti1Image(x.astype(dtype), affine)
    if scale is not None:
        img.header.set_slope_inter(*scale)
    nifti_fixture.save(img, str(path))
    return str(path)


def bids_tree(root) -> list[dict]:
    """The files and the index records (``input``, ``target``, ``subject``, ``contrast``)."""
    records = []
    for n, (shape, dtype, scale) in enumerate(NII_FILES):
        contrast, paths = f"T{1 + n % 2}w", []
        for field, seed in (("64mT_data", n), ("3T_data", 10 + n)):
            d = Path(root) / field / f"sub-{n:04d}" / "anat"
            d.mkdir(parents=True)
            paths.append(nii(d / f"sub-{n:04d}_{contrast}.nii.gz", shape, dtype, scale, seed))
        records.append({"input": paths[0], "target": paths[1], "subject": f"sub-{n:04d}",
                        "contrast": contrast})  # fmt: skip
    return records


# --- the digest cases -----------------------------------------------------------------------
def _slice_npy() -> list:
    from spectramr.data.plane.datasets.slice_npy import SliceDataset as S

    outs = []
    with tempfile.TemporaryDirectory() as root:
        for mode in MODES:
            for dtype in NPY_DTYPES:
                d = Path(root) / f"{mode}_{np.dtype(dtype).name}"
                d.mkdir()
                files = npy_files(d, dtype)
                with precision(mode):
                    outs += [read_all(S(**kw), root) for kw in npy_kwargs(d, files)]
        empty = Path(root) / "empty"
        empty.mkdir()
        outs += [error(lambda: S()), error(lambda: S(str(empty))).replace(root, "<tmp>")]
        bad = Path(root) / "bad"
        bad.mkdir()
        for shape in NPY_BAD_SHAPES:
            np.save(bad / "sub-1_T1_slice1.npy", np.zeros(shape, np.float32))
            outs.append(error(lambda: S(str(bad))[0]).replace(root, "<tmp>"))
        np.save(bad / "sub-1_T1_slice1.npy", np.zeros((2, 3, 3), np.float32))
        outs.append(error(lambda: S(str(bad), transform=boom)[0]).replace(root, "<tmp>"))
        f32 = npy_files(Path(root) / "single_float32", np.float32)
        nii_path = str(Path(root) / "x.nii.gz")
        outs.append(error(lambda: S(file_list=[*f32, nii_path])).replace(root, "<tmp>"))
        for dt in NPY_FORTRAN:
            d = Path(root) / f"fortran_{dt[1:]}"
            d.mkdir()
            x = np.random.default_rng(1).standard_normal((2, 6, 5)) * 50
            np.save(d / "sub-1_T1_slice1.npy", np.asfortranarray(x.astype(dt)))
            outs.append(item_view(S(str(d))[0], root))
    return outs


def _png_paired() -> list:
    from spectramr.data.plane.datasets.png_paired import PngPairedDataset as G

    outs = []
    with tempfile.TemporaryDirectory() as root:
        records = png_tree(root)
        for mode in MODES:
            with precision(mode):
                ds = G(records)
                outs += [read_all(ds, root), len(ds.dry_iter())]
        (Path(root) / "A_HRSI" / "s0.png").unlink()
        outs.append(error(lambda: G(records)[0]).replace(root, "<tmp>"))
    return outs


def _bids_paired() -> list:
    from spectramr.data.plane.datasets.bids_paired import BidsPairedDataset as B

    outs = []
    with tempfile.TemporaryDirectory() as root:
        records = bids_tree(root)
        for mode in MODES:
            with precision(mode):
                ds = B(records)
                outs += [read_all(ds, root), len(ds.dry_iter())]
        mha = [{"input": "/x/a.mha", "target": "/x/b.nii", "subject": "sub-1", "contrast": "T1w"}]
        outs.append(error(lambda: B(mha)))
        five = [
            nii(Path(root) / f"{n}.nii.gz", (3, 3, 2, 1, 2), "float32", None, n) for n in (0, 1)
        ]
        rec = [{"input": five[0], "target": five[1], "subject": "sub-1", "contrast": "T1w"}]
        outs.append(error(lambda: B(rec)[0]).replace(root, "<tmp>"))
    return outs


CASES = {"slice_npy": _slice_npy, "png_paired": _png_paired, "bids_paired": _bids_paired}
