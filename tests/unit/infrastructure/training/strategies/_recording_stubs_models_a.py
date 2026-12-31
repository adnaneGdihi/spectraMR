"""Stand-ins and batch fields for the diffusion, GAN and parameter-mapping strategies; fills the shared tables."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from spectramr.models.generative.beta_vae_gan import BetaVAEGAN
from spectramr.models.generators.cascaded_diffusion_generator import CascadedDiffusionGenerator
from spectramr.models.generators.mrf_pulse_design import MRFPulseDesign
from spectramr.models.generators.multi_param_mapping import MultiParamMapping
from spectramr.models.generators.siren_pinn import SirenSensNet
from spectramr.models.generators.windowed_sequence_denoiser import WindowedSequenceDenoiser

from . import _strategy_recording_stubs as stubs
from ._diffusion_golden import B, GoldenStub
from ._diffusion_golden import H as SIZE


class _ScoreStub(GoldenStub):
    """An eps-predicting generator over a linear-beta schedule, as the ambient step reads it."""

    timesteps = 1000

    def _alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        betas = torch.linspace(1e-4, 0.02, self.timesteps)
        return torch.cumprod(1.0 - betas, 0)[t].view(-1, 1, 1, 1)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self._alpha_bar(t)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def _model_forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward(x_t)

    def _predict_start_from_noise(
        self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
    ) -> torch.Tensor:
        a = self._alpha_bar(t)
        return (x_t - (1 - a).sqrt() * eps) / a.sqrt()


def _real(cls: type[nn.Module]) -> Callable[[dict[str, Any]], nn.Module]:
    """The real network at the arm's ``model_kwargs`` (the frozen arms declare tiny widths)."""
    return lambda m: cls(
        in_channels=m["in_channels"], out_channels=m["out_channels"], **m["model_kwargs"]
    )


stubs.GENERATORS["score"] = _ScoreStub
stubs.REAL.update(
    beta_vae_gan=_real(BetaVAEGAN),
    cascade=_real(CascadedDiffusionGenerator),
    mrf_pulse=lambda m: MRFPulseDesign(**m["model_kwargs"]),
    param_maps=_real(MultiParamMapping),
    siren=_real(SirenSensNet),
    windowed=_real(WindowedSequenceDenoiser),
)


def _triplet(value: tuple[float, float, float]) -> Callable[[Any], torch.Tensor]:
    """One header-protocol value per contrast (T1 IR, T2 TSE, FLAIR), per sample."""
    return lambda c: torch.tensor([value]).repeat(B, 1)


def _four_coil_kspace(config: Any) -> torch.Tensor:
    gen = torch.Generator().manual_seed(7)
    return torch.randn(B, 4, SIZE, SIZE, dtype=torch.complex64, generator=gen)


stubs.FIELDS.update(
    acq_tr=_triplet((2000.0, 5000.0, 9000.0)),
    acq_te=_triplet((10.0, 90.0, 90.0)),
    acq_ti=_triplet((800.0, 0.0, 2500.0)),
    acq_esp=_triplet((10.0, 10.0, 10.0)),
    acq_etl=_triplet((4.0, 16.0, 16.0)),
    acq_refocus_deg=_triplet((150.0, 150.0, 150.0)),
    sequence_family=_triplet((1.0, 0.0, 1.0)),
    # Noise units: the qmap signal masks keep voxels above 3 sigma.
    noise_target=lambda c: (
        4 + 20 * torch.rand(B, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(8))
    ),
    measured_kspace=_four_coil_kspace,
)
