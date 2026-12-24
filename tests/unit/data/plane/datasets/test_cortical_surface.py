"""Parity of the plane ``CorticalSurfaceDataset`` with its owner: per item the same dict keys in
order, ``image`` and grid dtypes, shapes and bytes (bitwise) and the same stamps, for NIfTI and
``.npy`` volumes with ``.npy`` grids of several dtypes, a custom ``grid_suffix`` and volumes
without a grid, in every precision mode; GIFTI and CIFTI grids equal to nibabel's float32 read, and
the FreeSurfer companion refused by name."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.collation._same import bits
from tests.unit.data.plane.datasets.test_universal_nifti import _nii
from tests.utils.nibabel_oracle import nib

owner_mod = twin(__name__, "spectramr.data.datasets.cortical_surface_dataset")

plane_mod = pytest.importorskip(
    "spectramr.data.plane.datasets.cortical_surface", exc_type=ImportError
)

SHAPE = (6, 5, 4, 3)
GRID = "_cortex_flatten_grid_override"


def assert_same_dict(got: dict, want: dict) -> None:
    assert list(got) == list(want)
    for k in want:
        g, w = got[k], want[k]
        assert type(g) is type(w), k
        if isinstance(w, torch.Tensor):
            assert (g.dtype, tuple(g.shape)) == (w.dtype, tuple(w.shape)), k
            assert torch.equal(bits(g), bits(w)), k
        else:
            assert g == w, k


def _root(tmp_path, suffix: str):
    root = tmp_path / "bold"
    root.mkdir()
    g = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _nii(root / "a.nii.gz", SHAPE, np.int16, None, 1)
        _nii(root / "b.nii", SHAPE, np.float64, None, 2)
    np.save(root / "c.npy", (g.standard_normal(SHAPE) * 9).astype(np.float32))
    np.save(root / f"a{suffix}", (g.standard_normal((32, 32, 2)) * 5).astype(np.float64))
    np.save(root / f"c{suffix}", g.integers(-50, 50, (16, 16)).astype(np.int16))
    return root


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize("suffix", ["_cortex_flatten.npy", "_grid.npy"])
def test_items_match_the_owner(tmp_path, monkeypatch, mode, suffix):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        root = _root(tmp_path, suffix)
        want = owner_mod.CorticalSurfaceDataset(root, grid_suffix=suffix)
        got = plane_mod.CorticalSurfaceDataset(root, grid_suffix=suffix)
        assert len(got) == len(want) and got.volume_ds.files == want.volume_ds.files
        grids = 0
        for i in range(len(want)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = want[i]
            g = got[i]
            assert_same_dict(g, w)
            grids += GRID in w
        assert grids == 2
    finally:
        configure_precision(PrecisionPlan())


def _write_gifti(path, seed: int) -> None:
    grid = np.random.default_rng(seed).standard_normal((8, 9, 2)).astype(np.float32)
    arrays = [nib.gifti.GiftiDataArray(grid, datatype="NIFTI_TYPE_FLOAT32")]
    nib.gifti.GiftiImage(darrays=arrays).to_filename(str(path))


def _write_cifti(path, seed: int) -> None:
    c2 = nib.cifti2
    cols = c2.BrainModelAxis.from_mask(np.ones(11, bool), name="CortexLeft")
    header = c2.Cifti2Header.from_axes((c2.ScalarAxis(["u", "v"]), cols))
    data = np.random.default_rng(seed).standard_normal((2, 11)).astype(np.float32)
    c2.Cifti2Image(data, header).to_filename(str(path))


def _nibabel_grid(path) -> np.ndarray:
    image = nib.load(str(path))
    data = image.darrays[0].data if path.suffix == ".gii" else image.get_fdata()
    return np.asarray(data, dtype=np.float32)


WRITERS = {".gii": _write_gifti, ".dscalar.nii": _write_cifti}


@pytest.mark.parametrize("kind", WRITERS)
@pytest.mark.parametrize("name", ["a.nii.gz", "b.nii", "c.npy"])
def test_a_surface_companion_is_served_as_nibabel_reads_it(tmp_path, kind, name):
    root = _root(tmp_path, "_grid.npy")
    companion = root / f"{name.split('.')[0]}_cortex_flatten{kind}"
    without = plane_mod.CorticalSurfaceDataset(root)
    WRITERS[kind](companion, 3)
    ds = plane_mod.CorticalSurfaceDataset(root)
    # The companion is a link of its volume, never a volume of its own.
    assert ds.volume_ds.files == without.volume_ds.files and ds.digest != without.digest
    for i, path in enumerate(ds.volume_ds.files):
        assert (GRID in ds[i]) == (path.name == name)
    got = ds[ds.volume_ds.files.index(root / name)][GRID]
    want = _nibabel_grid(companion)
    assert got.dtype == torch.float32 and tuple(got.shape) == want.shape
    assert got.numpy().tobytes() == want.tobytes()


def test_the_first_companion_in_order_is_served(tmp_path):
    root = _root(tmp_path, "_grid.npy")
    _write_gifti(root / "b_cortex_flatten.gii", 1)
    _write_cifti(root / "b_cortex_flatten.dscalar.nii", 2)
    np.save(root / "b_grid.npy", np.zeros((4, 4, 2), np.float32))
    for suffix, shape in (("_grid.npy", (4, 4, 2)), ("_cortex_flatten.npy", (8, 9, 2))):
        ds = plane_mod.CorticalSurfaceDataset(root, grid_suffix=suffix)
        assert ds[ds.volume_ds.files.index(root / "b.nii")][GRID].shape == shape


def test_a_freesurfer_companion_is_refused_by_name(tmp_path):
    root = _root(tmp_path, "_grid.npy")
    (root / "b_cortex_flatten.curv").write_bytes(b"x")
    with pytest.raises(NotImplementedError, match=r"a '\.curv' grid companion"):
        plane_mod.CorticalSurfaceDataset(root)


@pytest.mark.parametrize(("kind", "format_name"), [(".gii", "GIFTI"), (".dscalar.nii", "CIFTI")])
def test_an_unreadable_surface_grid_raises_an_os_error(tmp_path, kind, format_name):
    root = _root(tmp_path, "_grid.npy")
    (root / f"b_cortex_flatten{kind}").write_bytes(b"x")
    ds = plane_mod.CorticalSurfaceDataset(root)
    with pytest.raises(OSError, match=f"cortical surface: {format_name} read failed"):
        ds[ds.volume_ds.files.index(root / "b.nii")]


def test_an_unreadable_npy_grid_raises_an_os_error(tmp_path):
    root = _root(tmp_path, "_grid.npy")
    (root / "b_grid.npy").write_bytes(b"not an npy")
    ds = plane_mod.CorticalSurfaceDataset(root, grid_suffix="_grid.npy")
    with pytest.raises(OSError, match="cortical surface: npy read failed"):
        ds[ds.volume_ds.files.index(root / "b.nii")]
