"""Step inputs of ComplexKspaceDiffusionStrategy."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import PreparedInputs


def flat_rows(x: torch.Tensor) -> torch.Tensor:
    """``(B, C, H, W, D)`` -> ``(B*D, C, H, W)``, the order ``_prepare_validation_data`` uses."""
    if x.dim() != 5:
        return x
    b, c, h, w, d = x.shape
    return x.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)


def _as_complex(x: torch.Tensor) -> torch.Tensor:
    """Real-interleaved ``(B, 2C, H, W)`` -> complex ``(B, C, H, W)``; raises on an odd count."""
    if x.dim() != 4 or x.shape[1] % 2 != 0:
        raise ValueError(
            "complex k-space diffusion expects real-interleaved (B, 2C, H, W) k-space; "
            f"got {tuple(x.shape)}."
        )
    return torch.complex(x[:, 0::2], x[:, 1::2])


def measurement_scale(y: torch.Tensor, floor: float = 1e-8) -> torch.Tensor:
    """Per-sample ``max |ifft2c(y)|`` (coil-RSS), shaped ``(B, 1, 1, 1)``."""
    image = ifft2c(_as_complex(y))
    rss = image.abs().pow(2).sum(dim=1).sqrt()
    return rss.flatten(1).amax(dim=1).clamp_min(floor).view(-1, 1, 1, 1)


def complex_kspace_inputs(self: Any, step: TrainingStepInput) -> PreparedInputs:
    """``k_t`` of the scaled full k-space; the drawn noise is what the net is graded on."""
    batch = self._resolve_legacy_batch(step.input_batch, step.extras)
    gen = getattr(self.env, "generator", None)
    k0 = read_batch_field(batch, "target")
    y = read_batch_field(batch, "input")
    if gen is None or k0 is None or y is None:
        raise ValueError(
            "complex k-space diffusion needs env.generator, batch['target'] (fully sampled "
            "k-space) and batch['input'] (the measurement); got "
            f"generator={gen is not None}, target={k0 is not None}, input={y is not None}."
        )
    k0 = flat_rows(k0).to(self.device, non_blocking=True)
    y = flat_rows(y).to(self.device, non_blocking=True)
    scale = measurement_scale(y)
    x0 = k0 / scale
    t = self.scheduler.sample_timesteps(x0.shape[0])
    eps = torch.randn_like(x0)
    x_t = self.scheduler.q_sample(x0, t, eps)
    self._declare_model_input(
        {"model_input": x_t, "target": x0},
        in_kspace_keys={"model_input", "target"},
        extra={
            "model_input_key": "model_input",
            "provenance": dict(self._resolved_kspace_diffusion),
            "note": (
                "The network sees k_t = sqrt(abar_t) k_0/s + sqrt(1 - abar_t) eps, formed "
                "inside this step, with s = max |ifft2c(y)|; 'first_steps/input_prepared' "
                "is the loader's measurement, not the model input."
            ),
        },
    )
    return PreparedInputs(x_t, batch_context={"gen": gen, "t": t, "target": eps})
