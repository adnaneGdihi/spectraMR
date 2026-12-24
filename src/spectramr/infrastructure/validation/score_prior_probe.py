"""Tier-2 probe for a generator whose backbone is a score prior (``model.score_prior``).

Such a backbone is trained by denoising score matching through ``score_prior.denoise`` and
sampled under ``torch.no_grad()``; its forward refuses to build a graph. The generic probe's
grad-mode forward + backward therefore tests nothing training runs. This probe runs the two
paths that do run: a DSM backward through ``denoise``, and the sampling forward of the whole
generator under ``no_grad`` with a synthetic mask, unit-RSS maps and a shortened sampler.
"""

from __future__ import annotations

import logging
import time
import traceback
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

#: Reverse steps the probe's sampling forward runs; enough to execute every sampler stage.
PROBE_SAMPLER_STEPS = 2
_NO_GRADIENT = "the DSM backward through score_prior.denoise reached no score-network parameter."


def _dsm_backward(prior: nn.Module, batch: int, size: tuple[int, int], device: str) -> str | None:
    """One DSM step on a noisy synthetic image; the failure message, or None."""
    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(batch, 2, *size, generator=gen).to(device)
    t = torch.rand(batch, generator=gen).clamp_min(1e-3).to(device)
    sigma = prior.sde.sigma(t).view(-1, 1, 1, 1)
    x_t = x0 + sigma * torch.randn_like(x0)
    prior.zero_grad(set_to_none=True)
    loss = (prior.denoise(x_t, t) - x0).pow(2).mean()
    if not torch.isfinite(loss):
        return f"score_prior.denoise DSM loss is not finite ({float(loss)})."
    if not loss.requires_grad:
        return _NO_GRADIENT
    loss.backward()
    grads = [p.grad for p in prior.parameters() if p.requires_grad]
    if not any(g is not None and g.abs().sum() > 0 for g in grads):
        return _NO_GRADIENT
    if not all(g is None or torch.isfinite(g).all() for g in grads):
        return "the DSM backward through score_prior.denoise produced a non-finite gradient."
    return None


def _sampling_forward(
    model: nn.Module, prior: nn.Module, coils: int, batch: int, size: tuple[int, int], device: str
) -> str | None:
    """The generator's sampling forward with a shortened sampler; the failure message, or None."""
    h, w = size
    mask = torch.zeros(batch, 1, h, w, device=device)
    mask[..., ::2] = 1.0
    mask[..., w // 2 - 2 : w // 2 + 2] = 1.0
    maps = torch.randn(batch, coils, h, w, dtype=torch.complex64, device=device)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    x = 0.1 * torch.randn(batch, 2 * coils, h, w, device=device) * mask
    kwargs: dict[str, Any] = {"mask": mask, "kspace_measured": x, "smaps": maps}
    if hasattr(model, "contrast_embedding"):
        kwargs["contrast_idx"] = torch.zeros(batch, dtype=torch.long, device=device)
    steps = torch.full((batch,), int(model.num_timesteps) - 1, device=device)
    saved = (prior.num_steps, prior.sde)
    was_training = model.training
    try:
        prior.num_steps = PROBE_SAMPLER_STEPS
        prior.sde = type(prior.sde)(prior.sigma_min, prior.sigma_max, N=PROBE_SAMPLER_STEPS)
        model.eval()
        with torch.no_grad():
            out = model(x, steps, **kwargs)
    finally:
        prior.num_steps, prior.sde = saved
        model.train(was_training)
    out = out[0] if isinstance(out, tuple) else out
    if out.shape != x.shape:
        return f"sampling forward returned {tuple(out.shape)} for input {tuple(x.shape)}."
    if not torch.isfinite(out).all():
        return "sampling forward produced non-finite values."
    return None


def _category(stage: str, failure: str) -> str:
    if stage != "dsm":
        return "forward_pass_shape"
    return "dead_loss" if failure == _NO_GRADIENT else "nan_in_loss"


def score_prior_probe(
    model: nn.Module,
    prior: nn.Module,
    *,
    in_channels: int,
    patch_size: list[int],
    batch_size: int,
    device: str,
    model_type: str,
    t0: float,
) -> Any:
    """Probe what training (DSM) and validation (no-grad sampling) run on a score prior."""
    from spectramr.infrastructure.validation.forward_probe import ProbeResult

    size = (int(patch_size[0]), int(patch_size[-1]))
    shortenable = all(hasattr(prior, a) for a in ("num_steps", "sde", "sigma_min", "sigma_max"))
    stage, tb = "dsm", None
    try:
        failure = _dsm_backward(prior, batch_size, size, device)
        if failure is None and shortenable:
            stage = "sampling"
            failure = _sampling_forward(model, prior, in_channels // 2, batch_size, size, device)
    except Exception as exc:
        failure, tb = f"{type(exc).__name__}: {exc}", traceback.format_exc()
    elapsed = time.perf_counter() - t0
    if failure is not None:
        return ProbeResult(
            passed=False,
            category=_category(stage, failure),
            message=f"{model_type} score prior, {stage} check: {failure}",
            severity="error",
            yaml_keys=["model.model_kwargs"],
            device=device,
            elapsed_seconds=elapsed,
            traceback=tb,
        )
    sampled = (
        f"sampling forward under no_grad ran with {PROBE_SAMPLER_STEPS} sampler steps"
        if shortenable
        else "sampling forward SKIPPED: the prior exposes no step count to shorten"
    )
    if not shortenable:
        logger.warning("[probe] %s: %s.", model_type, sampled)
    return ProbeResult(
        passed=True,
        category="no_probe" if not shortenable else "forward_pass_shape",
        message=(
            f"{model_type} carries a score prior: the grad-mode forward check does not apply "
            "(its forward is sampling-only). DSM backward through score_prior.denoise reached "
            f"the score network; {sampled}."
        ),
        severity="info",
        device=device,
        elapsed_seconds=elapsed,
    )


__all__ = ["PROBE_SAMPLER_STEPS", "score_prior_probe"]
