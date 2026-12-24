"""Predictor-corrector sampling of a VE-SDE with k-space data consistency.

Reverse-diffusion predictor and Langevin corrector (Song et al., "Score-Based Generative
Modeling through Stochastic Differential Equations", ICLR 2021, Alg. 2), with the measured
k-space bins re-imposed after every update (Chung and Ye, "Score-based diffusion models for
accelerated MRI", MedIA 2022, Alg. 1). The caller names the consistency step
(:mod:`.pc_consistency`): ``grid_real`` for a real single-channel image, ``sense_complex`` for a
complex image under a multi-coil SENSE measurement. Every draw takes the caller's generator.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch
from torch import Tensor

from .pc_consistency import pc_consistency
from .registry import register_sampler

#: Song et al. (2021) VE-SDE defaults: Langevin signal-to-noise ratio, corrector steps per
#: noise level, and the smallest time the reverse chain reaches.
DEFAULT_SNR = 0.16
DEFAULT_CORRECTOR_STEPS = 1
SAMPLING_EPS = 1e-5

ScoreFn = Callable[[Tensor, Tensor], Tensor]


class VarianceExplodingSDE(Protocol):
    """What the sampler reads off ``score_sde.sde.VESDE`` (structural, to keep imports acyclic)."""

    sigma_max: float

    def sigma(self, t: Tensor) -> Tensor: ...


@register_sampler("pc_sampler_consistency")
class PCSamplerConsistency:
    """VE-SDE predictor-corrector sampler that keeps the acquired k-space.

    Args:
        score_fn: ``score_fn(x, t)`` returns the score of ``p_t`` at ``x`` for times ``t``
            of shape ``[B]``.
        sde: The VE-SDE the score was trained on; its ``sigma(t)`` sets every step size.
        n_steps: Number of noise levels between ``t = 1`` and ``t = SAMPLING_EPS``.
        snr: Langevin signal-to-noise ratio.
        corrector_steps: Langevin updates per noise level.
        consistency: The data-consistency step, a :data:`.pc_consistency.PC_CONSISTENCY` name.
        dc_weight: Weight of the consistency step; under ``grid_real`` the blend
            ``k + w * m * (y - k)`` with 1.0 a hard replacement, under ``sense_complex`` the
            Landweber step ``w / L``.
    """

    def __init__(
        self,
        score_fn: ScoreFn,
        sde: VarianceExplodingSDE,
        n_steps: int,
        *,
        consistency: str,
        snr: float = DEFAULT_SNR,
        corrector_steps: int = DEFAULT_CORRECTOR_STEPS,
        dc_weight: float = 1.0,
    ) -> None:
        if not (hasattr(sde, "sigma") and hasattr(sde, "sigma_max")):
            raise TypeError(
                f"pc_sampler_consistency integrates a VE-SDE, got {type(sde).__name__}."
            )
        if int(n_steps) < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}.")
        if snr <= 0.0:
            raise ValueError(f"snr must be > 0, got {snr}.")
        if int(corrector_steps) < 0:
            raise ValueError(f"corrector_steps must be >= 0, got {corrector_steps}.")
        if not 0.0 < dc_weight <= 1.0:
            raise ValueError(f"dc_weight must be in (0, 1], got {dc_weight}.")
        self.consistency_cls = pc_consistency(consistency)
        self.consistency = consistency
        self.score_fn = score_fn
        self.sde = sde
        self.n_steps = int(n_steps)
        self.snr = float(snr)
        self.corrector_steps = int(corrector_steps)
        self.dc_weight = float(dc_weight)

    def _langevin(self, x: Tensor, t_vec: Tensor, generator: torch.Generator | None) -> Tensor:
        score = self.score_fn(x, t_vec)
        noise = _randn(x.shape, generator, x)
        batch = x.shape[0]
        grad_norm = torch.linalg.vector_norm(score.reshape(batch, -1), dim=-1)
        noise_norm = torch.linalg.vector_norm(noise.reshape(batch, -1), dim=-1)
        if self.consistency_cls.per_sample_step:
            per_sample = (batch, *([1] * (x.dim() - 1)))
            grad_norm, noise_norm = grad_norm.view(per_sample), noise_norm.view(per_sample)
        else:
            grad_norm, noise_norm = grad_norm.mean(), noise_norm.mean()
        step = 2.0 * (self.snr * noise_norm / grad_norm.clamp_min(1e-12)) ** 2
        return x + step * score + torch.sqrt(2.0 * step) * noise

    def sample(
        self,
        measurement: Tensor,
        mask: Tensor,
        shape: tuple[int, ...] | torch.Size | None = None,
        *,
        maps: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw ``x ~ p(x | y)`` from the prior ``N(0, sigma_max^2 I)`` down to ``t = eps``.

        Args:
            measurement: Undersampled complex k-space ``y = m * F(x)``, ``[B, C, H, W]``.
            mask: Real sampling mask broadcastable to ``measurement``.
            shape: Image shape; defaults to ``measurement.shape`` under ``grid_real`` and is
                required under ``sense_complex``, whose image is ``[B, 2, H, W]``.
            maps: Complex coil maps ``[B, C, H, W]``, read only by ``sense_complex``.
            generator: Source of every random draw; ``None`` draws from the global RNG.

        Returns:
            The denoised final mean, real-valued, of ``shape``.
        """
        if measurement is None or mask is None:
            raise ValueError("pc_sampler_consistency needs both a measurement and its mask.")
        if not torch.is_complex(measurement):
            raise TypeError("measurement must be complex k-space (fft2c of the image).")
        if shape is None and self.consistency != "grid_real":
            raise ValueError(f"consistency={self.consistency!r} needs the image shape.")
        shape = tuple(measurement.shape if shape is None else shape)
        device = measurement.device
        mask = mask.to(device=device, dtype=torch.float32)
        project = self.consistency_cls(measurement, mask, self.dc_weight, maps)
        times = torch.linspace(1.0, SAMPLING_EPS, self.n_steps, device=device)
        sigmas = self.sde.sigma(times)
        # The final step steps to sigma = 0, so the chain ends on the noise-free mean.
        sigmas_next = torch.cat([sigmas[1:], sigmas.new_zeros(1)])
        x = _randn(shape, generator, times) * self.sde.sigma_max
        x_mean = x
        for i in range(self.n_steps):
            t_vec = times[i].expand(shape[0])
            for _ in range(self.corrector_steps):
                x = project(self._langevin(x, t_vec, generator))
            variance = sigmas[i] ** 2 - sigmas_next[i] ** 2
            x_mean = x + variance * self.score_fn(x, t_vec)
            x = x_mean + torch.sqrt(variance) * _randn(x.shape, generator, x)
            x_mean = project(x_mean)
            x = project(x)
        return x_mean


def _randn(
    shape: tuple[int, ...] | torch.Size, generator: torch.Generator | None, like: Tensor
) -> Tensor:
    """A standard normal draw on ``like``'s device and dtype, from ``generator``."""
    return torch.randn(shape, generator=generator, device=like.device, dtype=like.dtype)
