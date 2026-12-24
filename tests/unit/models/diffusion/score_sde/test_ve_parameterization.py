"""The VE denoiser parameterisation: input scaling, time scaling and Tweedie's score."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.diffusion.score_sde.sde import VESDE
from spectramr.models.diffusion.score_sde.ve_parameterization import (
    SCORE_MRI_TIME_SCALE,
    ve_denoise,
    ve_score,
)

pytestmark = pytest.mark.unit


def test_the_network_sees_the_vp_input_and_the_scaled_time() -> None:
    sde = VESDE(0.01, 50.0, N=10)
    seen = {}

    def net(x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, None]:
        seen.update(x=x, t=t)
        return 2.0 * x, None

    x_t = torch.randn(2, 1, 4, 4)
    t = torch.tensor([0.25, 0.75])
    out = ve_denoise(net, sde, x_t, t, SCORE_MRI_TIME_SCALE, form="x0")
    sigma = sde.sigma(t).view(-1, 1, 1, 1)
    assert torch.allclose(seen["x"], x_t / torch.sqrt(1.0 + sigma**2))
    assert torch.allclose(seen["t"], t * 999.0)
    assert torch.allclose(out, 2.0 * seen["x"])  # a tuple output yields its first element


def test_the_score_is_tweedie() -> None:
    sde = VESDE(0.01, 5.0, N=10)
    x0 = torch.randn(1, 2, 4, 4)
    x = torch.randn(1, 2, 4, 4)
    t = torch.tensor([0.5])
    score = ve_score(lambda z, s: x0.expand_as(z), sde, x, t, 1.0, form="x0")
    assert torch.allclose(score, (x0 - x) / sde.sigma(t) ** 2)


def test_an_unknown_form_raises() -> None:
    with pytest.raises(ValueError, match="registered"):
        ve_denoise(
            lambda z, s: z, VESDE(0.01, 5.0), torch.zeros(1, 1, 2, 2), torch.ones(1), 1.0, form="v"
        )


def test_noise_skip_turns_the_weighted_loss_into_noise_regression() -> None:
    """``||D - x0||^2 / sigma^2 == ||net - z||^2`` with ``D = x_t - sigma * net``."""
    sde = VESDE(0.01, 200.0)
    torch.manual_seed(0)
    x0, z, guess = torch.randn(3, 4, 2, 8, 8).unbind(0)
    t = torch.tensor([0.0, 0.3, 0.7, 1.0])
    sigma = sde.sigma(t).view(-1, 1, 1, 1)
    x_t = x0 + sigma * z
    d = ve_denoise(lambda inp, s: guess, sde, x_t, t, SCORE_MRI_TIME_SCALE, form="noise_skip")
    weighted = ((d - x0) ** 2 / sigma**2).mean(dim=(1, 2, 3))
    assert torch.allclose(weighted, ((guess - z) ** 2).mean(dim=(1, 2, 3)), rtol=1e-4, atol=1e-5)
    score = ve_score(lambda inp, s: guess, sde, x_t, t, SCORE_MRI_TIME_SCALE, form="noise_skip")
    # Compared at noise scale: (D - x_t) cancels to float32 precision of x_t, then / sigma^2.
    assert torch.allclose(score * sigma, -guess, atol=1e-4)


@pytest.mark.parametrize(("form", "flat"), [("noise_skip", True), ("x0", False)])
def test_an_untrained_network_has_a_loss_flat_in_sigma_only_with_the_skip(
    form: str, flat: bool
) -> None:
    """Zero output: noise_skip gives E||z||^2 = 1 per pixel at every sigma; x0 spans decades."""
    sde = VESDE(0.01, 200.0)
    torch.manual_seed(1)
    x0 = torch.rand(1, 2, 32, 32)
    losses = []
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        tt = torch.tensor([t])
        sigma = sde.sigma(tt).view(-1, 1, 1, 1)
        x_t = x0 + sigma * torch.randn_like(x0)
        d = ve_denoise(lambda inp, s: torch.zeros_like(inp), sde, x_t, tt, 1.0, form=form)
        losses.append(float(((d - x0) ** 2 / sigma**2).mean()))
    spread = max(losses) / min(losses)
    if flat:
        assert all(0.8 < v < 1.2 for v in losses), losses
    else:
        assert spread > 1e6, losses
