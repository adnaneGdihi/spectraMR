"""Normalization returns the floating dtype it was given (the data-layer precision plan)."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.normalization.image_spec import ImageNormalizationSpec
from spectramr.data.plane.project.normalization import ImageNormalizationTransform, KSpaceNormalizationTransform

_DTYPES = [torch.float32, torch.float64, torch.complex64]


def _subject(data: torch.Tensor) -> tio.Subject:
    return tio.Subject(
        input=tio.ScalarImage(tensor=data.clone()), target=tio.ScalarImage(tensor=data.clone())
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("domain", ["kspace", "image"])
@pytest.mark.parametrize("log", [False, True])
def test_kspace_normalization_keeps_the_dtype(dtype, domain, log) -> None:
    gen = torch.Generator().manual_seed(0)
    data = (torch.randn(4, 16, 16, 1, generator=gen, dtype=torch.float64) * 100).to(dtype)
    transform = KSpaceNormalizationTransform(
        log_scaling=log, scale_domain=domain, center_fraction=0.25
    )
    out = transform(_subject(data))
    assert out["input"].data.dtype == dtype
    assert out["target"].data.dtype == dtype


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    ("kind", "kwargs"),
    [("percentile", {"clamp": False}), ("standard", {}), ("minmax", {})],
)
def test_image_normalization_keeps_the_dtype(dtype, kind, kwargs) -> None:
    gen = torch.Generator().manual_seed(0)
    data = torch.rand(1, 16, 16, 1, generator=gen, dtype=torch.float64).to(dtype)
    spec = ImageNormalizationSpec.from_declared(kind, "nifti", kwargs)
    out = ImageNormalizationTransform(spec)(_subject(data))
    # z-score and min-max take the magnitude of complex input by design.
    expected = torch.float32 if dtype.is_complex and kind != "percentile" else dtype
    assert out["input"].data.dtype == expected
