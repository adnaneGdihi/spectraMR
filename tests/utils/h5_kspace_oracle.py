"""The h5py k-space read the native reader replaced: the oracle the tests compare it with."""

from __future__ import annotations

import operator

import numpy as np
import torch

from spectramr.data.h5_kspace_decode import kspace_to_complex64
from spectramr.data.precision import active_precision


def read_h5_kspace(ds, slice_index: int | slice | None = None) -> np.ndarray:
    """Read one slice, a slice range, or the whole array, of an open HDF5 ``kspace`` dataset.

    The single spelling of the HDF5 k-space read. :meth:`FastMRIH5Strategy.load`
    keeps a real store without a real/imag pair as real, so it converts the result
    itself; every other route takes complex64 through
    :func:`~spectramr.data.h5_kspace_decode.read_h5_kspace_complex64`.

    Args:
        ds: The open ``h5py.Dataset`` (``f["kspace"]``); the caller keeps the
            file handle and its own presence check.
        slice_index: ``None`` reads the whole array (``ds[()]``). An int reads
            ``ds[slice_index]`` along the leading axis, which h5py drops, so a
            ``(S, C, H, W)`` store yields ``(C, H, W)``. A ``slice`` with
            non-negative bounds and step 1 reads that range, axis kept; a stop past
            the end is clipped as numpy clips it.

    Returns:
        The numpy array h5py hands back. A ``complex128`` store comes back as
        ``complex64`` (one owner for the k-space dtype: both routes must agree);
        every other dtype is untouched.

    Raises:
        IndexError: ``slice_index`` is outside ``[0, ds.shape[0])``. h5py's own
            error for that case does not name the slice count, and a negative
            index would wrap silently, so the bound is checked here.
        TypeError: ``slice_index`` is not an integer or a slice.
        ValueError: a ``slice`` with a negative bound or a step other than 1.
    """
    if slice_index is None:
        return _hold_complex(ds[()])
    if isinstance(slice_index, slice):
        bounds = (slice_index.start, slice_index.stop)
        if slice_index.step not in (None, 1) or any(b is not None and b < 0 for b in bounds):
            raise ValueError(f"slice range {slice_index} must have non-negative bounds and step 1")
        return _hold_complex(ds[slice_index])
    index = operator.index(slice_index)
    # Every real ``h5py.Dataset`` carries ``shape``; the bound is checked
    # against it so a negative index cannot wrap and an overrun names the
    # count. A stand-in without ``shape`` (the e2e tests hand in a list) is
    # indexed natively and still raises IndexError on overrun.
    shape = getattr(ds, "shape", None)
    if shape is not None:
        n_slices = int(shape[0]) if len(shape) else 0
        if not 0 <= index < n_slices:
            raise IndexError(
                f"slice_index={index} is out of range for the kspace dataset "
                f"{getattr(ds, 'name', '?')!s} in "
                f"{getattr(getattr(ds, 'file', None), 'filename', '?')!s}: "
                f"it has {n_slices} slice(s) (shape {tuple(shape)})."
            )
    return _hold_complex(ds[index])


def _hold_complex(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "c":
        return active_precision().cast_array(arr)
    return arr


def read_h5_kspace_complex64(ds, slice_index: int | slice | None = None) -> torch.Tensor:
    return kspace_to_complex64(read_h5_kspace(ds, slice_index))
