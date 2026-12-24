"""Fourier-KAN: Kolmogorov-Arnold Network with Fourier Basis.

Innovation IV (SOTA 2.0): Fourier-KAN for High-Frequency Recovery.

Mathematical Foundation:
    KAN Theorem: f(x) = sum_q Phi_q ( sum_p phi_{q,p} (x_p) )

    In Fourier-KAN, activation functions phi are learnable Fourier series:
    phi(x) = sum_{k=1}^K [ a_k sin(k pi x) + b_k cos(k pi x) ]

    Efficient Implementation:
    Instead of summing individual scalar functions, we use matrix operations:
    y = Linear(x) + FourierBasis(x) @ FourierCoeffs
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from spectramr.models.initialization import kan_layer


@kan_layer
class FourierKANLayer(nn.Module):
    """Dense layer with Fourier Basis activations."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        add_bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size  # Number of frequencies

        # 1. Base Linear Layer (SiLU activation approximation / residual)
        self.base_linear = nn.Linear(in_features, out_features, bias=add_bias)

        # 2. Fourier Coefficients
        # Shape: [out, in, 2 * grid] -> but optimized
        # We want to compute: sum_{in} phi(x_in)
        # phi(x) has 2*grid parameters.
        # Total params: in * out * 2 * grid

        # We can implement as:
        # basis = [sin(1 pi x), cos(1 pi x), ..., sin(K pi x), cos(K pi x)] -> Shape [B, in, 2K]
        # output = basis * weights

        self.fourier_coeffs = nn.Parameter(
            torch.randn(out_features, in_features, 2 * grid_size)
            / (math.sqrt(in_features) * grid_size)
        )
        # k*pi for k = 1..K: a constant of the layer, kept out of the state dict.
        self.register_buffer(
            "k_pi", torch.arange(1, grid_size + 1, dtype=torch.float32) * math.pi, persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [..., in_features]. Should be normalized to [-1, 1] essentially."""
        x_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)  # [N, In]

        base_out = self.base_linear(x_flat)

        # Angles k*pi*x for k = 1..K, then the [sin | cos] basis: [N, In, 2K].
        angles = x_flat.unsqueeze(-1) * self.k_pi.to(x_flat.dtype)
        basis = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        # y[n, o] = sum_{i, b} basis[n, i, b] * coeffs[o, i, b], as one GEMM.
        kan_out = nn.functional.linear(basis.flatten(1), self.fourier_coeffs.flatten(1))

        out = base_out + kan_out
        return out.view(*x_shape[:-1], self.out_features)


class KANBlock(nn.Module):
    """Feed-Forward Network using Fourier KAN Layers."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.layer1 = FourierKANLayer(in_dim, hidden_dim)
        self.layer2 = FourierKANLayer(hidden_dim, in_dim)
        self.act = nn.SiLU()  # KANs usually have activation on edges, but we can add mixing
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize input to [-1, 1] range for Fourier stability?
        # KAN usually expects inputs in bounded range.
        # LayerNorm usually gives mean 0 std 1. Tanh map might be good.

        x_norm = torch.tanh(x)  # Soft clamp to region of interest

        x = self.layer1(x_norm)
        x = self.act(x)
        x = self.dropout(x)
        x = self.layer2(torch.tanh(x))
        x = self.dropout(x)
        return x
