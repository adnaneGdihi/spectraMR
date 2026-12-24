"""``ForegroundMaskExtractor`` against ``data/transforms/foreground_mask_extractor.py``: the threshold
mask bitwise for real dtypes (torch's quantile rank and lerp), complex inputs, an all-zero source,
an existing mask kept, the sidecar file read, refusals."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.foreground_mask_extractor")


def _entries(dtype=torch.float32, zero=False):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 9, 7, 3, generator=g).abs() * 50
    x[:, :2] = 0
    if zero:
        x.zero_()
    if dtype.is_complex:
        x = torch.complex(x, torch.randn(x.shape, generator=g))
    return {"input": ("scalar", x.to(dtype)), "target": ("scalar", x.real.float()), "id": 1}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16, torch.uint8])
@pytest.mark.parametrize("threshold", [0.05, 0.5, 0.0])
@pytest.mark.parametrize("zero", [False, True])
def test_the_threshold_mask_is_bitwise_the_owners(dtype, threshold, zero):
    e = _entries(dtype, zero)
    want = owner.ForegroundMaskExtractor(threshold=threshold)(build(owner_tio, e))
    got = P.ForegroundMaskExtractor(threshold=threshold)(build(T, e))
    assert_same(want, got)


def test_a_complex_source_agrees_off_the_threshold():
    e = _entries(torch.complex64)
    want = owner.ForegroundMaskExtractor()(build(owner_tio, e))["foreground_mask"].data
    got = P.ForegroundMaskExtractor()(build(T, e))["foreground_mask"].data
    assert got.dtype == want.dtype and (got != want).sum() <= 1


def test_an_existing_mask_and_a_named_source_are_the_owners():
    e = _entries()
    e["foreground_mask"] = ("label", torch.ones(1, 9, 7, 3))
    kw = {"source_image": "target", "mask_name": "foreground_mask"}
    assert_same(owner.ForegroundMaskExtractor(**kw)(build(owner_tio, e)),
                P.ForegroundMaskExtractor(**kw)(build(T, e)))  # fmt: skip


def test_refusals_are_the_owners():
    for kw in ({"source_image": "absent"}, {"allow_lazy": False}):
        with pytest.raises((KeyError, ValueError)) as want:
            owner.ForegroundMaskExtractor(**kw)(build(owner_tio, _entries()))
        with pytest.raises(want.type) as got:
            P.ForegroundMaskExtractor(**kw)(build(T, _entries()))
        assert str(got.value) == str(want.value)


def test_a_sidecar_mask_is_read_as_the_owner(tmp_path):
    import numpy as np

    from tests.utils import nifti_fixture as nii

    volume = (torch.rand(9, 7, 3) * 10).numpy().astype(np.float32)
    nii.save(nii.Nifti1Image(volume, np.eye(4)), tmp_path / "scan.nii.gz")
    nii.save(
        nii.Nifti1Image((volume > 5).astype(np.uint8), np.eye(4)), tmp_path / "scan_mask.nii.gz"
    )
    got = P.ForegroundMaskExtractor()(T.Subject(input=T.ScalarImage(tmp_path / "scan.nii.gz")))
    got = got["foreground_mask"]
    assert type(got).__name__ == "LabelMap"
    assert torch.equal(got.data, torch.from_numpy((volume > 5).astype(np.uint8))[None])
    s = owner_tio.Subject(input=owner_tio.ScalarImage(tmp_path / "scan.nii.gz"))
    try:  # the volumes backend refuses the owner's path-plus-affine LabelMap (line 122)
        want = owner.ForegroundMaskExtractor()(s)["foreground_mask"]
    except ValueError as e:
        assert "affine without a tensor" in str(e)
        return
    assert type(want).__name__ == "LabelMap" and torch.equal(want.data, got.data)
