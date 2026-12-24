"""Characterization of the spectramr_io affine helpers against the nibabel twins they replaced."""

from __future__ import annotations

import itertools

import nibabel as nib
import numpy as np
import pytest

from spectramr.data import affine_ops


def _affine(perm, flips, rng):
    matrix = np.zeros((3, 3))
    for i, p in enumerate(perm):
        matrix[i, p] = flips[i] * rng.uniform(0.5, 3.0)
    aff = np.eye(4)
    aff[:3, :3] = matrix.T
    aff[:3, 3] = rng.normal(size=3) * 10
    return aff


CASES = [
    (perm, flips)
    for perm in itertools.permutations(range(3))
    for flips in itertools.product((1, -1), repeat=3)
]


@pytest.mark.parametrize(("perm", "flips"), CASES)
def test_native_matches_nibabel_on_every_axis_orientation(perm, flips):
    rng = np.random.default_rng(0)
    aff = _affine(perm, flips, rng)
    data = rng.normal(size=(4, 5, 6)).astype(np.float32)
    zooms = tuple(float(z) for z in np.linalg.norm(aff[:3, :3], axis=0).astype(np.float32))
    ref = nib.as_closest_canonical(nib.Nifti1Image(data, aff))
    out, new_aff = affine_ops.canonical(data, aff)
    assert np.array_equal(np.asarray(ref.dataobj), out) and np.array_equal(ref.affine, new_aff)
    assert affine_ops.canonical_zooms(zooms, aff, new_aff) == tuple(
        float(z) for z in ref.header.get_zooms()[:3]
    )
    assert affine_ops.axcodes(aff) == nib.aff2axcodes(aff)
    pts = rng.normal(size=(7, 3))
    assert np.array_equal(affine_ops.apply_affine(aff, pts), nib.affines.apply_affine(aff, pts))
    assert np.array_equal(
        affine_ops.apply_affine(aff, [1, 2, 3]), nib.affines.apply_affine(aff, [1, 2, 3])
    )


def test_canonical_is_a_bitwise_copy_through_the_reorient_op(monkeypatch):
    from tests.unit.infrastructure.physics._sio_spy import spy_ops

    seen = spy_ops(monkeypatch)
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    aff = np.diag([-1.0, 1.0, 1.0, 1.0])
    out, _ = affine_ops.canonical(data, aff)
    assert ("reorient", "cpu") in seen and np.array_equal(out, data[::-1])
    assert not np.shares_memory(out, data)
    assert "cpu" in affine_ops.extension_for("t").reorient_backends()
    with pytest.raises(ValueError, match="3-D"):
        affine_ops.canonical(data[..., None], aff)
