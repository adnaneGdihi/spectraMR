"""The per-rung input of an image_undersampling arm tracks R and matches the loader's alias."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.image_undersampling import RetrospectiveImageUndersampling
from spectramr.infrastructure.training.utils.image_rung_input import realias_from_target


def _target() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(2, 1, 32, 32)


def test_rung_error_grows_with_acceleration() -> None:
    target = _target()
    err = {
        r: (realias_from_target(target, r, 0.08) - target).abs().mean().item()
        for r in (2, 4, 8, 16)
    }
    assert err[2] < err[4] < err[8] < err[16]


def test_matches_the_loader_transform_at_its_rung() -> None:
    target = _target()
    transform = RetrospectiveImageUndersampling(acceleration=4.0, center_fraction=0.08)
    rows = []
    for b in range(target.shape[0]):
        subject = tio.Subject(
            input=tio.ScalarImage(tensor=target[b].unsqueeze(-1).clone()),
            target=tio.ScalarImage(tensor=target[b].unsqueeze(-1)),
        )
        rows.append(transform(subject)["input"].data[..., 0])
    torch.testing.assert_close(
        realias_from_target(target, 4.0, 0.08), torch.stack(rows), atol=1e-5, rtol=0
    )


def test_rejects_a_non_4d_target() -> None:
    with pytest.raises(ValueError, match="B, C, H, W"):
        realias_from_target(torch.rand(1, 1, 8, 8, 2), 4.0, 0.08)


def test_rung_measurement_is_the_masked_fft_of_the_target_and_its_alias_matches() -> None:
    from spectramr.infrastructure.physics.fft_ops import ifft2c
    from spectramr.infrastructure.training.utils.image_rung_input import (
        rung_measurement_from_target,
    )

    target = _target()
    y, mask = rung_measurement_from_target(target, 4.0, 0.08)
    assert y.is_complex() and mask.shape == (2, 1, 32, 32)
    torch.testing.assert_close(ifft2c(y).abs(), realias_from_target(target, 4.0, 0.08))
