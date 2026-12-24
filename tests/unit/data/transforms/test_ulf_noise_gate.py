"""Behaviour of ``ULFNoiseGate``, which moved out of ``mri_transforms`` into its own module."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.ulf_noise_gate import NoiseGateTransform




@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_transform_keeps_the_dtype_it_is_given(dtype: torch.dtype) -> None:
    data = torch.arange(1, 101, dtype=dtype).reshape(1, 10, 10, 1)
    subject = tio.Subject(input=tio.ScalarImage(tensor=data.clone()))
    out = NoiseGateTransform(("input",))(subject)["input"].data
    assert out.dtype == dtype
    assert torch.equal(out.reshape(-1)[:5], torch.zeros(5, dtype=dtype))
    assert torch.equal(out.reshape(-1)[5:], data.reshape(-1)[5:])


def test_transform_refuses_complex_data() -> None:
    real = torch.arange(1, 101, dtype=torch.float32).reshape(1, 10, 10, 1)
    data = torch.complex(real, real)
    subject = tio.Subject(input=tio.ScalarImage(tensor=data))
    with pytest.raises(TypeError, match="defined on real data"):
        NoiseGateTransform(("input",))(subject)


def test_transform_skips_an_absent_target_and_refuses_an_absent_input() -> None:
    data = torch.arange(1, 101, dtype=torch.float32).reshape(1, 10, 10, 1)
    subject = tio.Subject(input=tio.ScalarImage(tensor=data.clone()))
    NoiseGateTransform(("input", "target"))(subject)
    with pytest.raises(KeyError, match="'input'"):
        NoiseGateTransform(("input",))(tio.Subject(target=tio.ScalarImage(tensor=data)))
