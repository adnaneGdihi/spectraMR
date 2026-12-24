"""Kernel-prediction filtering: row-stochastic weights and the three exact identities."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.blocks.kernel_prediction import (
    KernelPredictionHead,
    apply_kernel,
    centre_weight,
    kernel_weights,
    mallows_risk,
    noise_gain,
)

pytestmark = pytest.mark.unit
WINDOW, SIZE = 5, 12


def _weights(batch: int = 2, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return kernel_weights(
        2.0 * torch.randn(batch, WINDOW**2, SIZE, SIZE, generator=generator), WINDOW
    )


def test_rows_sum_to_one_over_measured_pixels_only() -> None:
    weights = _weights()
    assert torch.allclose(weights.sum(1), torch.ones(2, SIZE, SIZE), atol=1e-6)
    # Corner pixel: only the (window // 2 + 1)^2 taps inside the image carry weight.
    assert int((weights[0, :, 0, 0] > 0).sum()) == (WINDOW // 2 + 1) ** 2
    assert torch.allclose(
        apply_kernel(weights, torch.ones(2, 3, SIZE, SIZE)), torch.ones(2, 3, SIZE, SIZE), atol=1e-6
    )


def test_centre_only_kernel_is_the_identity() -> None:
    logits = torch.full((1, WINDOW**2, SIZE, SIZE), -30.0)
    logits[:, WINDOW**2 // 2] = 30.0
    image = torch.randn(1, 4, SIZE, SIZE)
    filtered, weights = KernelPredictionHead(WINDOW)(logits, image)
    assert torch.allclose(filtered, image, atol=1e-5)
    assert torch.allclose(noise_gain(weights), torch.ones(1, SIZE, SIZE), atol=1e-5)


def test_response_is_linear_and_bounded_by_the_window() -> None:
    weights = _weights()
    a, b = torch.randn(2, 2, SIZE, SIZE), torch.randn(2, 2, SIZE, SIZE)
    assert torch.allclose(
        apply_kernel(weights, a + 3 * b),
        apply_kernel(weights, a) + 3 * apply_kernel(weights, b),
        atol=1e-5,
    )
    out = apply_kernel(weights, a)
    assert out.max() <= a.max() + 1e-6 and out.min() >= a.min() - 1e-6


def test_variance_map_matches_monte_carlo_including_the_border() -> None:
    torch.manual_seed(0)
    weights = _weights(batch=1)
    draws = torch.stack(
        [apply_kernel(weights, 0.5 * torch.randn(1, 1, SIZE, SIZE))[0, 0] for _ in range(4000)]
    )
    predicted = 0.25 * noise_gain(weights)[0]
    ratio = draws.var(0) / predicted
    assert abs(ratio.mean().item() - 1.0) < 0.02
    assert abs(ratio[0].mean().item() - 1.0) < 0.05  # first row, where taps are masked


def test_mallows_risk_tracks_the_true_error_without_the_clean_image() -> None:
    torch.manual_seed(0)
    weights = _weights(batch=64, seed=1)
    clean = torch.rand(64, 2, SIZE, SIZE)
    sigma = torch.tensor([0.3, 0.5])
    noisy = clean + sigma.view(1, 2, 1, 1) * torch.randn_like(clean)
    filtered = apply_kernel(weights, noisy)
    truth = (filtered - clean).square().mean()
    assert abs(mallows_risk(filtered, noisy, weights, sigma**2) - truth) / truth < 0.05
    assert centre_weight(weights).shape == (64, SIZE, SIZE)


def test_bad_shapes_and_complex_input_raise() -> None:
    with pytest.raises(ValueError, match="odd"):
        KernelPredictionHead(4)
    with pytest.raises(ValueError, match="logits must be"):
        kernel_weights(torch.zeros(1, 9, SIZE, SIZE), WINDOW)
    with pytest.raises(ValueError, match="real tensors"):
        apply_kernel(_weights(), torch.zeros(2, 1, SIZE, SIZE, dtype=torch.complex64))
    with pytest.raises(ValueError, match="noise_variance"):
        mallows_risk(
            torch.zeros(2, 2, SIZE, SIZE), torch.zeros(2, 2, SIZE, SIZE), _weights(), torch.ones(3)
        )
