"""Shared check that a reader record equals what the library returned directly."""

from __future__ import annotations

import numpy as np
import torch

def assert_record_equals(record, expected: np.ndarray, *, affine: np.ndarray | None = None) -> None:
    """Same shape, dtype, values and (when given) affine; no reorientation, no cast."""
    got = record.array
    want = torch.from_numpy(np.ascontiguousarray(expected).astype(expected.dtype.newbyteorder("=")))
    assert tuple(got.shape) == tuple(want.shape), f"shape {tuple(got.shape)} != {tuple(want.shape)}"
    assert got.dtype == want.dtype, f"dtype {got.dtype} != {want.dtype}"
    assert torch.equal(got, want), "values differ"
    if affine is not None:
        rec_affine = record.attrs["affine"]
        assert rec_affine is not None and rec_affine.dtype == np.float64, (
            "affine missing or not float64"
        )
        assert np.array_equal(rec_affine, affine), "affine differs"
