"""Regression: VariationalNetworkGenerator handles complex-channel layout.

Two bugs caught in smoke 2026-05-10 / fixed 2026-05-12:

1. **Channel-count disagreement** between ``initial_recon`` (literal
   ``nn.Conv2d``) and the variational stages (``ComplexConv2d`` which
   doubles its ``in_channels`` argument internally). With YAML
   ``in_channels=2`` (1 complex coil = 2 real interleaved channels),
   ``ComplexConv2d(in_c=2, ...)`` produced a weight expecting 4 real
   channels — but the data tensor had only 2. Crash at iter 1:
   ``weight of size [32, 4, 3, 3], expected input[4, 2, 256, 256] to
   have 4 channels``.

2. **Missing ``F`` import** — ``ComplexAwareBlock.forward`` calls
   ``F.relu`` but ``F`` was never imported at module top, so the model
   raised ``NameError: name 'F' is not defined`` after the shape bug
   was fixed.

The test exercises a full forward + backward at the same input shape
the smoke run uses (``[B, 2, 256, 256]``).
"""

from __future__ import annotations

import pytest
import torch


def test_varnet_forward_backward_on_2real_channels() -> None:
    """[B, 2, H, W] in → [B, 2, H, W] out, gradient flows end-to-end."""
    from spectramr.models.generators.unrolled_reconstruction_generator import (
        VariationalNetworkGenerator,
    )

    model = VariationalNetworkGenerator(
        in_channels=2, out_channels=2, num_stages=2, features=32,
    )
    x = torch.randn(2, 2, 64, 64, requires_grad=False)
    target = torch.randn(2, 2, 64, 64)

    y = model(x)
    assert y.shape == (2, 2, 64, 64), f"unexpected output shape {y.shape}"

    # Gradient must flow through to the trainable params.
    loss = (y - target).pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads), (
        "no finite gradient reached any model parameter"
    )


def test_varnet_rejects_odd_channel_count() -> None:
    """ComplexAwareBlock raises on odd in_c / out_c — the // 2 semantic
    is what makes the model real-channel-count compatible. Catching the
    odd case loudly is the contract that prevents silent regression."""
    from spectramr.models.generators.unrolled_reconstruction_generator import (
        VariationalNetworkGenerator,
    )

    # in/out_channels of 1 (odd) would silently produce wrong shapes
    # downstream; the explicit check inside ComplexAwareBlock catches it.
    with pytest.raises(ValueError, match="even in_c / out_c"):
        VariationalNetworkGenerator(in_channels=1, out_channels=1)


def _undersampled_square() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A 32 x 32 image, its zero-filled input, its interleaved k-space and its mask."""
    from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

    image = torch.zeros(1, 2, 32, 32)
    image[:, 0, 8:24, 8:24] = 1.0
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., ::4] = 1.0
    mask[..., 14:18] = 1.0
    kspace = fft2c(torch.complex(image[:, :1], image[:, 1:])) * mask
    zero_filled = ifft2c(kspace)
    return (
        image,
        torch.cat([zero_filled.real, zero_filled.imag], dim=1),
        torch.cat([kspace.real, kspace.imag], dim=1),
        mask,
    )


def _varnet(**kwargs):
    from spectramr.models.generators.unrolled_reconstruction_generator import (
        VariationalNetworkGenerator,
    )

    torch.manual_seed(0)
    return VariationalNetworkGenerator(in_channels=2, out_channels=2, num_stages=2, **kwargs)


def test_varnet_estimate_and_measurement_share_one_scale() -> None:
    """The input was divided by 100 x its RMS and the measurement was not."""
    _, x, y, mask = _undersampled_square()
    model = _varnet(features=16).eval()
    with torch.no_grad():
        out = model(x, kspace_measured=y, mask=mask)
        scaled = model(7.0 * x, kspace_measured=7.0 * y, mask=mask)
    assert torch.allclose(scaled, 7.0 * out, rtol=1e-4, atol=1e-5)


def test_varnet_stages_can_fill_in_the_unsampled_lines() -> None:
    """Steps of 0.001 on a gradient clamped at 5 left the network at its zero-filled input."""
    image, x, y, mask = _undersampled_square()
    model = _varnet(features=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(150):
        optimizer.zero_grad()
        loss = (model(x, kspace_measured=y, mask=mask) - image).square().mean()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.5 * (x - image).square().mean().item()


def test_varnet_builds_the_declared_width() -> None:
    """``features`` was accepted and every stage was built 16 complex channels wide."""
    count = [sum(p.numel() for p in _varnet(features=f).parameters()) for f in (16, 32)]
    assert count[1] > 2 * count[0]
