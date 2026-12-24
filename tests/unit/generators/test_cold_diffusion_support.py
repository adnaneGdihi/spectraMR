"""The cold-diffusion config defaults and the denoiser signature probe."""

from torch import nn

from spectramr.models.generators.cold_diffusion_support import (
    ColdDiffusionGeneratorConfig,
    _denoiser_capabilities,
)


class _TimeOnly(nn.Module):
    def forward(self, x, t):
        return x


class _DeclaresNoCond(nn.Module):
    consumes_cond = False

    def forward(self, x, t, cond):
        return x


def test_signature_decides_unless_the_model_declares() -> None:
    assert _denoiser_capabilities(_TimeOnly()) == (True, False)
    assert _denoiser_capabilities(_DeclaresNoCond()) == (True, False)


def test_config_defaults() -> None:
    cfg = ColdDiffusionGeneratorConfig()
    assert cfg.timesteps == 1000 and cfg.restoration_steps == 1
