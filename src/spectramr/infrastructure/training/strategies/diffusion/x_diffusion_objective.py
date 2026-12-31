"""Noise schedule and validation forward of XDiffusionTrainingStrategy."""

import itertools
import math
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws
from spectramr.models.diffusion.reverse_path import resolve_reverse_steps


def _require_same_shape(prediction: torch.Tensor, reference: torch.Tensor, where: str) -> None:
    """The x0-predictor must return the tensor it was fed in shape; a 2D<->3D generator cannot."""
    if tuple(prediction.shape) != tuple(reference.shape):
        raise ConfigurationError(
            f"X-Diffusion {where}: the generator returned {tuple(prediction.shape)} for a "
            f"{tuple(reference.shape)} input. The diffusion loss and reverse chain need an "
            "x0-prediction of the input's own shape; XDiffusionGenerator maps a 4D slice to a "
            "5D volume (and back), so pair it with a same-dimension denoiser instead."
        )


def _validation_generator_forward(
    self, input_batch: torch.Tensor, batch_idx: int | None = None
) -> Any:
    """Sample the target from noise, conditioned on the source, as training fits it.

    Training noises the TARGET on the cosine ᾱ schedule and regresses x0 given the
    source embedding and t; validation therefore runs the deterministic (DDIM) chain of
    that same x0-predictor.
    """
    generator = self.env.generator
    gen_forward = getattr(unwrap_model(generator), "forward", generator)
    num_timesteps = int(self.config.training.diffusion.timesteps)
    from spectramr.infrastructure.training.strategies.mixins.utils import timestep_kwarg_for

    time_kwarg = timestep_kwarg_for(gen_forward)
    kwargs: dict[str, Any] = {}
    encoder = getattr(self, "condition_encoder", None)
    if encoder is not None:
        cond_kwarg = self._resolve_condition_forward_kwarg(gen_forward)
        kwargs[cond_kwarg] = self._condition_embedding(encoder(input_batch), cond_kwarg)
    val = self.config.validation
    diff = self.config.training.diffusion
    steps = resolve_reverse_steps(
        val.sampling.steps if val is not None else None,
        getattr(diff, "sampling_steps", None),
        num_timesteps,
    )
    # Descending DDIM grid ending at t=0; the full chain when no step count is declared.
    count = num_timesteps - 1 if steps is None else max(1, min(int(steps), num_timesteps - 1))
    grid = torch.linspace(num_timesteps - 1, 0, count + 1).round().long().tolist()
    view = (-1, *([1] * (input_batch.dim() - 1)))
    with fixed_validation_draws(input_batch.device, batch_idx):
        x = torch.randn_like(input_batch)
        batch = x.shape[0]
        for step, prev in itertools.pairwise(grid):
            t = torch.full((batch,), step, device=x.device, dtype=torch.long)
            call = dict(kwargs)
            if time_kwarg is not None:
                call[time_kwarg] = t
            x0 = generator(x, **call)
            if isinstance(x0, (tuple, list)):
                x0 = x0[0]
            self._require_same_shape(x0, x, "validation")
            ab = self._cosine_alpha_bar(t, num_timesteps).to(x.device).view(view)
            t_prev = torch.full_like(t, prev)
            ab_prev = self._cosine_alpha_bar(t_prev, num_timesteps).to(x.device).view(view)
            eps = (x - ab.sqrt() * x0) / (1.0 - ab).sqrt()
            x = ab_prev.sqrt() * x0 + (1.0 - ab_prev).sqrt() * eps
    return x


def _cosine_alpha_bar(t: torch.Tensor, num_timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cumulative product ᾱ_t for a Nichol-Dhariwal cosine schedule.

    Returns ᾱ_t ∈ (0, 1] per element of ``t`` (continuous fraction
    ``t / num_timesteps``). Self-contained so the strategy needs no
    precomputed buffer table (it is not an ``nn.Module``).
    """
    f0 = math.cos(s / (1.0 + s) * math.pi / 2.0) ** 2
    frac = (t.float() / float(num_timesteps)).clamp(0.0, 1.0)
    f_t = torch.cos((frac + s) / (1.0 + s) * math.pi / 2.0) ** 2
    return (f_t / f0).clamp(1e-4, 1.0)
