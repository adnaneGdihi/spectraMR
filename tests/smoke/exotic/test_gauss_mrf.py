"""Tests for Gauss-MRF (SOTA 2.0).

Verifies:
- Continuous Dictionary shape and differentiability.
- The GaussMRF image-to-image forward.
"""

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from spectramr.models.volumetric.gauss_mrf import ContinuousDictionary, GaussMRF

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@settings(deadline=None)
@given(
    batch_size=st.integers(min_value=1, max_value=2),
    num_points=st.integers(min_value=50, max_value=100),
)
def test_continuous_dictionary_grads(batch_size, num_points):
    """Test gradient flow from signal to tissue params."""
    dictionary = ContinuousDictionary().to(device)

    # Tissue Params: [B, N, 3] (T1, T2, PD)
    tissue_params = torch.rand(
        batch_size, num_points, 3, device=device, requires_grad=True
    )
    seq_params = torch.rand(batch_size, 3, device=device)

    # The dictionary is its own module; GaussMRF is an image-to-image network.
    signal = dictionary(tissue_params, seq_params)

    assert signal.shape == (batch_size, num_points, 2)

    # Scalar loss
    loss = signal.sum()
    loss.backward()

    # Check gradients
    assert tissue_params.grad is not None
    assert torch.abs(tissue_params.grad).sum() > 0


def test_gauss_mrf_forward():
    """GaussMRF maps ``[B, C, H, W]`` to the same shape and passes gradient to its input."""
    model = GaussMRF(in_channels=2, hidden_dim=16).to(device)
    x = torch.randn(1, 2, 16, 16, device=device, requires_grad=True)

    out = model(x)

    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


if __name__ == "__main__":
    pytest.main([__file__])
