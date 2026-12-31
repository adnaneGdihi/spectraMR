"""The pixel-space reverse chain validation samples with; ``infer`` calls the same function.

One owner for how a pixel ε- or x0-prediction arm is sampled from noise, and for how
``training.diffusion.condition_on_input`` conditions each step, so a predict output and a
validation metric describe one procedure.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from spectramr.infrastructure.training.schedulers.diffusion_scheduler import DiffusionScheduler

#: ``predict(x_t, t_vec) -> network output`` for one reverse step.
StepPredictor = Callable[[torch.Tensor, torch.Tensor], torch.Tensor | tuple]

#: ``law(like, t_vec) -> zero-mean unit-variance noise``: a non-Gaussian forward process.
NoiseLaw = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

#: ``draw(shape) -> standard normal tensor``: the source of every random tensor in the chain.
Draw = Callable[[tuple[int, ...]], torch.Tensor]


def concat_input_condition(noised: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
    """``cat([noised, condition], dim=1)``, the condition resized to the noised grid if needed.

    Raises:
        ValueError: The batch sizes differ.
    """
    if condition.shape[0] != noised.shape[0]:
        raise ValueError(
            "condition_on_input: batch-size mismatch between input "
            f"({condition.shape[0]}) and noised target ({noised.shape[0]})."
        )
    if condition.shape[2:] != noised.shape[2:]:
        mode = "trilinear" if condition.dim() == 5 else "bilinear"
        condition = F.interpolate(condition, size=noised.shape[2:], mode=mode, align_corners=False)
    return torch.cat([noised, condition], dim=1)


def _steps(x: torch.Tensor, t: int) -> torch.Tensor:
    return torch.full((x.shape[0],), t, dtype=torch.long, device=x.device)


def _noise(x: torch.Tensor, t: int, draw: Draw | None, law: NoiseLaw | None) -> torch.Tensor:
    """One standardised draw of ``x``'s shape at step ``t``."""
    if draw is not None:
        return draw(tuple(x.shape))
    return torch.randn_like(x) if law is None else law(x, _steps(x, t))


def sample_pixel_chain(
    scheduler: DiffusionScheduler,
    *,
    horizon: int,
    steps: int | None,
    shape: tuple[int, ...] | torch.Size,
    predict: StepPredictor,
    x0_prediction: bool,
    project: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    draw: Draw | None = None,
    start: tuple[torch.Tensor, int] | None = None,
    noise_law: NoiseLaw | None = None,
) -> torch.Tensor:
    """Reverse-sample from ``randn(shape)`` to t = 0 on the training ``scheduler``.

    A full-length chain (``steps`` ``None`` or >= ``horizon``) takes the ancestral DDPM step
    ``scheduler.denoise_step``; a shorter one takes deterministic DDIM hops over a strided
    schedule. ``x0_prediction`` reads the network output as the clean sample and converts it
    to the ε the posterior steps consume. ``project(x, t_prev)`` runs after every step
    (``t_prev = -1`` after the last). ``draw`` supplies x_T and every posterior draw; without
    it they come from the global RNG, as validation draws them under its pinned scope.
    ``start = (image, t0)`` begins at ``q(x_t0 | image)`` instead of at noise. ``noise_law``
    replaces the Gaussian law of every draw that ``draw`` does not supply.

    Raises:
        ValueError: The network output does not have the sample's shape.
    """
    if start is not None:
        horizon = start[1] + 1
    steps = horizon if steps is None else min(int(steps), horizon)
    if steps >= horizon:
        seq = list(range(horizon - 1, -1, -1))
    else:
        seq = sorted(
            set(torch.linspace(horizon - 1, 0, steps).round().long().tolist()),
            reverse=True,
        )
    device = scheduler.device
    x = torch.zeros(tuple(shape), device=device)
    noise = _noise(x, horizon - 1, draw, noise_law)
    x = noise if start is None else scheduler.q_sample(start[0], _steps(x, horizon - 1), noise)
    batch = x.shape[0]
    for i, t in enumerate(seq):
        t_prev = seq[i + 1] if i + 1 < len(seq) else -1
        t_vec = torch.full((batch,), t, dtype=torch.long, device=device)
        eps = predict(x, t_vec)
        if isinstance(eps, tuple):
            eps = eps[0]
        if x0_prediction and eps.shape == x.shape:
            sqrt_ab = scheduler._extract(scheduler.sqrt_alphas_cumprod.to(device), t_vec, x.shape)
            sqrt_1m_ab = scheduler._extract(
                scheduler.sqrt_one_minus_alphas_cumprod.to(device), t_vec, x.shape
            )
            eps = (x - sqrt_ab * eps) / sqrt_1m_ab
        if eps.shape != x.shape:
            raise ValueError(
                f"pixel ε-prediction sampler: model returned {tuple(eps.shape)}, "
                f"expected {tuple(x.shape)}."
            )
        if steps >= horizon:
            x = scheduler.denoise_step(x, eps, t_vec, noise=_noise(x, t, draw, noise_law))
        else:
            x = scheduler.ddim_step(x, t, t_prev, eps)
        if project is not None:
            x = project(x, t_prev)
    return x


__all__ = ["Draw", "NoiseLaw", "StepPredictor", "concat_input_condition", "sample_pixel_chain"]
