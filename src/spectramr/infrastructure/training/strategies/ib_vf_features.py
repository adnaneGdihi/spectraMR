"""Feature body of IBVFTrainingStrategy, moved out of the class file."""

from __future__ import annotations

import logging
from typing import Any

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.simulator_builder import (
    acquired_kwargs,
    post_twin_crop_kwargs,
)

logger = logging.getLogger(__name__)


def ib_features(
    self: Any, target_complex: torch.Tensor, batch: Any = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Run the SSOT simulator (same instance/config as the parent loss path)
    # to obtain the corrupted acquisition; never re-parse config or build a
    # second simulator.
    corrupted_image, _marker_prior, joint_clean = self.simulator(
        target_complex, **acquired_kwargs(batch, target_complex), **post_twin_crop_kwargs(self)
    )

    # Centred k-space of corrupted and clean acquisitions; fft2c handles
    # [B, C, H, W] (operates on the trailing two dims). Read the central
    # readout line (DC line) as the 1-D navigator m(t) per sample.
    k_corrupt = fft2c(corrupted_image)
    k_clean = fft2c(joint_clean)
    h = k_corrupt.shape[-2]
    dc_row = h // 2
    nav_corrupt = k_corrupt[..., dc_row, :]  # [B, C, W] complex
    nav_clean = k_clean[..., dc_row, :]
    # Collapse channels into the temporal axis so the navigator is [B, T].
    nav_corrupt = nav_corrupt.reshape(nav_corrupt.shape[0], -1)
    nav_clean = nav_clean.reshape(nav_clean.shape[0], -1)
    nav_residual = nav_corrupt - nav_clean

    # Encode with the strategy-owned 1-D navigator encoder (NOT the main
    # generator, which reconstructs the 2-D image for the parent VF path).
    # NavEncoder1D accepts a complex (B, T) sequence and splits real/imag.
    z_m = self.call_owned("nav_encoder", nav_corrupt)
    theta_hat = self.call_owned("nav_encoder", nav_residual)
    anatomy_features = self.call_owned("nav_encoder", nav_clean)
    return z_m, theta_hat, anatomy_features
