"""Complex64 k-space from an HDF5 read: the one step every complex-only route shares.

The native reader owns the read; this module owns the conversion to complex64. A store is either complex (h5py's ``r``/``i`` compound)
or real with a trailing real/imag axis of 2; any other layout raises.
"""

from __future__ import annotations

import numpy as np
import torch

from spectramr.data.precision import active_precision

__all__ = ["kspace_to_complex64", "kspace_to_held_complex"]

_NUMPY_COMPLEX = {torch.complex64: np.complex64, torch.complex128: np.complex128}


def kspace_to_complex64(raw: np.ndarray) -> torch.Tensor:
    """Complex64 tensor of a k-space array read from HDF5.

    Raises:
        ValueError: ``raw`` is neither complex nor real with a trailing axis of 2
            (a real store without the pair, or a compound with other field names).
    """
    if np.iscomplexobj(raw):
        return torch.from_numpy(np.asarray(raw, dtype=np.complex64))
    if raw.dtype.kind in "fiu" and raw.ndim >= 1 and raw.shape[-1] == 2:
        return torch.view_as_complex(torch.from_numpy(np.ascontiguousarray(raw, np.float32)))
    raise ValueError(
        f"kspace of dtype {raw.dtype} and shape {raw.shape} is neither complex nor real "
        "with a trailing real/imaginary axis of 2"
    )


def kspace_to_held_complex(raw: np.ndarray) -> torch.Tensor:
    """:func:`kspace_to_complex64`, but in the complex dtype the active precision plan holds.

    Converting straight to that dtype keeps a ``double`` run's float64 detail, which a
    complex64 conversion followed by a cast would already have rounded away.

    Raises:
        ValueError: as :func:`kspace_to_complex64`.
    """
    plan = active_precision()
    if np.iscomplexobj(raw):
        stored = torch.float64 if raw.dtype.itemsize > 8 else torch.float32
        held = plan.complex_dtype(stored)
        return torch.from_numpy(np.asarray(raw, dtype=_NUMPY_COMPLEX[held]))
    if raw.dtype.kind in "fiu" and raw.ndim >= 1 and raw.shape[-1] == 2:
        stored = torch.from_numpy(np.empty(0, raw.dtype.newbyteorder("="))).dtype
        real = np.float64 if plan.complex_dtype(stored) == torch.complex128 else np.float32
        return torch.view_as_complex(torch.from_numpy(np.ascontiguousarray(raw, real)))
    raise ValueError(
        f"kspace of dtype {raw.dtype} and shape {raw.shape} is neither complex nor real "
        "with a trailing real/imaginary axis of 2"
    )
