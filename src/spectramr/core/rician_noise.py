"""Image-domain Rician magnitude noise, shared by models/, data/ and infrastructure/."""

import torch


def absolute_sigma_rician(x: torch.Tensor, sigma: float | torch.Tensor) -> torch.Tensor:
    """``|x + sigma (n_R + i n_I)|``, ``sigma`` absolute, both fields from the global RNG, real first."""
    real = torch.randn_like(x) * sigma
    imag = torch.randn_like(x) * sigma
    return torch.sqrt((x + real) ** 2 + imag**2)
