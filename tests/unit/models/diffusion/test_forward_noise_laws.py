"""The Laplace and Rician forward noise the diffusion strategy draws."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.diffusion.laplace_diffusion import LaplaceDiffusion
from spectramr.models.diffusion.rician_diffusion import RicianDiffusion

T = 20


@pytest.mark.parametrize(
    ("process", "excess_or_skew"), [(LaplaceDiffusion, "kurtosis"), (RicianDiffusion, "skew")]
)
def test_the_forward_noise_is_standardised_and_not_gaussian(process, excess_or_skew) -> None:
    torch.manual_seed(0)
    noise = process(timesteps=T, device="cpu").forward_noise(
        torch.zeros(1, 1, 400, 400), torch.tensor([0])
    )
    assert noise.mean().item() == pytest.approx(0.0, abs=0.02)
    assert noise.var().item() == pytest.approx(1.0, abs=0.03)
    if excess_or_skew == "kurtosis":
        assert (noise**4).mean().item() - 3.0 > 2.0
    else:
        assert (noise**3).mean().item() > 0.4
