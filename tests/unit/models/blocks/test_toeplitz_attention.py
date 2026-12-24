"""Tests for ToeplitzSpectralAttention."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.blocks.toeplitz_attention import ToeplitzSpectralAttention


def test_forward_shape_preserved() -> None:
    block = ToeplitzSpectralAttention(embed_dim=16, num_heads=4, token_len=32)
    x = torch.randn(2, 32, 16)
    out = block(x)
    assert out.shape == x.shape


def test_complexity_is_n_log_n() -> None:
    """Reported FLOPs grow as N log N, not N²."""
    f_64 = ToeplitzSpectralAttention.expected_flops(64, 16)
    f_128 = ToeplitzSpectralAttention.expected_flops(128, 16)
    # Doubling N should give a less-than-4x increase (vs full attention).
    assert f_128 < 4 * f_64


def test_init_validation() -> None:
    with pytest.raises(ValueError):
        ToeplitzSpectralAttention(embed_dim=15, num_heads=4, token_len=32)
    with pytest.raises(ValueError):
        ToeplitzSpectralAttention(embed_dim=16, num_heads=4, token_len=1)


def test_forward_invalid_shape() -> None:
    block = ToeplitzSpectralAttention(embed_dim=16, num_heads=4, token_len=32)
    with pytest.raises(ValueError):
        block(torch.randn(2, 16))  # missing token axis
    with pytest.raises(ValueError):
        block(torch.randn(2, 33, 16))  # wrong token_len
    with pytest.raises(ValueError):
        block(torch.randn(2, 32, 8))  # wrong embed_dim


def test_gradient_flow() -> None:
    block = ToeplitzSpectralAttention(embed_dim=8, num_heads=2, token_len=16)
    x = torch.randn(1, 16, 8, requires_grad=True)
    out = block(x)
    out.sum().backward()
    assert x.grad is not None
    assert not torch.allclose(block.tau.grad, torch.zeros_like(block.tau.grad))


def test_initial_kernel_is_normalised() -> None:
    block = ToeplitzSpectralAttention(embed_dim=4, num_heads=1, token_len=16)
    assert torch.allclose(
        block.tau[0].sum(), torch.tensor(1.0), atol=1e-4
    )


def test_init_kernel_is_local_not_far_lag():
    """The Gaussian init must weight nearby tokens most (lag 0 is the peak)."""
    torch.manual_seed(0)
    n = 16
    block = ToeplitzSpectralAttention(embed_dim=4, num_heads=1, token_len=n)
    with torch.no_grad():
        block.in_proj.weight.copy_(torch.eye(4))
        block.in_proj.bias.zero_()
        block.out_proj.weight.copy_(torch.eye(4))
        block.out_proj.bias.zero_()
        kernel = torch.zeros(n, n)
        for j in range(n):
            x = torch.zeros(1, n, 4)
            x[0, j, 0] = 1.0
            kernel[:, j] = block(x)[0, :, 0]
    lag = torch.tensor([[abs(i - j) for j in range(n)] for i in range(n)])
    assert kernel[lag == 0].mean() > kernel[lag == n - 1].mean()
    assert kernel[lag == 1].mean() > kernel[lag == n // 2].mean()
