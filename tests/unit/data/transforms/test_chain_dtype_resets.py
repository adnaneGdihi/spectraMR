"""Transforms inside a loader chain compute in the dtype they are given, not a fixed float32."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.precision import PrecisionPlan, configure_precision
from spectramr.data.plane.project.homomorphic_bias_field import HomomorphicBiasFieldCorrection
from spectramr.data.plane.project.physics_sync import PhysicsSynchronization

pytestmark = pytest.mark.unit


def _image(dtype: torch.dtype) -> torch.Tensor:
    x = torch.rand((1, 16, 12, 3), generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    return x.to(dtype)




@pytest.mark.parametrize(
    ("dtype", "expected"), [(torch.float32, torch.float32), (torch.float64, torch.float64)]
)
def test_physics_synchronization_kspace_follows_the_image(dtype, expected) -> None:
    subject = tio.Subject(input=tio.ScalarImage(tensor=_image(dtype)))
    out = PhysicsSynchronization(source_key="input")(subject)
    assert out["kspace"].data.dtype == expected


def test_physics_synchronization_float32_is_the_complex64_transform() -> None:
    from spectramr.infrastructure.physics.fft_ops import fft2c

    image = _image(torch.float32)
    out = PhysicsSynchronization(source_key="input")(
        tio.Subject(input=tio.ScalarImage(tensor=image))
    )
    k = fft2c(image.to(torch.complex64).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    expected = torch.view_as_real(k).permute(0, 4, 1, 2, 3).flatten(0, 1)
    assert torch.equal(out["kspace"].data, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_homomorphic_bias_correction_keeps_its_precision(dtype) -> None:
    subject = tio.Subject(input=tio.ScalarImage(tensor=_image(dtype) + 0.1))
    out = HomomorphicBiasFieldCorrection(kernel_size=5, smoothness=2.0)(subject)
    assert out["input"].data.dtype == dtype
    assert out["input_log_bias"].data.dtype == dtype


def test_multi_echo_stacks_files_in_the_compute_precision(tmp_path) -> None:
    import numpy as np

    from spectramr.data.plane.project.multi_echo import BundleMultiEcho
    from tests.utils import nifti_fixture as nii

    paths = []
    for echo in (1, 2):
        path = tmp_path / f"sub-01_echo-{echo}_T2w.nii.gz"
        nii.save(nii.Nifti1Image(np.full((4, 4, 2), float(echo)), np.eye(4)), path)
        paths.append(str(path))
    configure_precision(PrecisionPlan("double", torch.float64))
    try:
        subject = tio.Subject(
            input=tio.ScalarImage(tensor=torch.zeros(1, 4, 4, 2, dtype=torch.float64)),
            sibling_echo_paths=paths,
            acquisition_metadata={"TE": [10.0, 20.0]},
        )
        out = BundleMultiEcho()(subject)
    finally:
        configure_precision(PrecisionPlan())
    assert out["input"].data.dtype == torch.float64
