"""MRFDiPhSampler steps through the shared, strided DDIM step."""

from __future__ import annotations

import torch
from torch import nn

from spectramr.models.diffusion.mrf_diph.mrf_diph_sampler import MRFDiPhSampler


class _StubDiffusion:
    def __init__(self, steps: int = 100) -> None:
        self.device = torch.device("cpu")
        self.timesteps = steps
        betas = torch.linspace(1e-4, 0.02, steps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])


class _IdentityProjector(nn.Module):
    def project(self, signal, TR, TE, alpha=90.0):
        return signal


def test_first_strided_step_lands_on_the_strided_level() -> None:
    """5 steps over 100 levels visit 80, 60, ...; the own-copy step landed on level 79."""
    sampler = MRFDiPhSampler(
        _StubDiffusion(), _IdentityProjector(), lambda_physics=0.0, use_clipped_model_output=False
    )
    abar = sampler.alphas_cumprod
    shape = torch.Size((1, 1, 4, 4))
    x_start = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    x0 = torch.rand(shape, generator=torch.Generator().manual_seed(1)) * 0.5
    eps = (x_start - abar[80].sqrt() * x0) / (1 - abar[80]).sqrt()

    _, steps = sampler.sample(
        lambda x, t, cond=None: eps,
        shape,
        num_inference_steps=5,
        generator=torch.Generator().manual_seed(0),
        return_intermediates=True,
    )
    assert torch.equal(steps[0], x_start)
    assert torch.allclose(steps[1], abar[60].sqrt() * x0 + (1 - abar[60]).sqrt() * eps, atol=1e-5)
    assert not torch.allclose(
        steps[1], abar[79].sqrt() * x0 + (1 - abar[79]).sqrt() * eps, atol=1e-3
    )
