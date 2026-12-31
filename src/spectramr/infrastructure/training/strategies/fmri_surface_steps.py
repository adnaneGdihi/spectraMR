"""Step inputs and terms of the fMRI surface strategies."""
# ruff: noqa: N806

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.manifolds.spd_manifold import (
    SPDManifold,
)
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.cortical_flatten import (
    disk_laplacian,
    flatten_pair_to_disk,
)
from spectramr.models.losses.elementary import shared_loss

from .engine import PreparedInputs, StepContext


def flattened_inputs(step: TrainingStepInput, owner: str) -> PreparedInputs:
    """Both images in the flattened disk coordinates."""
    x_disk, y_disk = flatten_pair_to_disk(
        step.input_batch,
        step.target_batch,
        read_batch_field(step.batch, "cortex_flatten_grid"),
        owner,
    )
    u = step.batch.get("conformal_factor")
    if isinstance(u, torch.Tensor):
        u = u.to(step.input_batch.device)
    return PreparedInputs(x_disk, batch_context={"target": y_disk, "conformal_factor": u})


def conformal_curvature(ctx: StepContext) -> torch.Tensor:
    """The conformal Laplacian residual; without ``u``, the L2 between the two Laplacians."""
    recon, y_disk = disk_laplacian(ctx.graded.pred), disk_laplacian(ctx.target)
    u = ctx.prepared.batch_context["conformal_factor"]
    if isinstance(u, torch.Tensor):
        return shared_loss("conformal_laplacian_residual")(recon, y_disk, conformal_factor=u)
    return shared_loss("l2")(recon, y_disk)


def log_uniform_sigma(self: Any, b: int, device: torch.device) -> torch.Tensor:
    """``b`` noise levels, log-uniform in ``[sigma_min, sigma_max]``."""
    # ``full`` fills on the device; ``torch.tensor(..., device=)`` copies from the host and waits.
    log_lo = torch.full((), self.sigma_min, device=device).log()
    log_hi = torch.full((), self.sigma_max, device=device).log()
    return (log_lo + torch.rand(b, device=device) * (log_hi - log_lo)).exp()


def noised_spd(strategy: Any, input_batch: torch.Tensor) -> PreparedInputs:
    """A clean SPD batch moved along a symmetric noise tangent; the score is what undoes it."""
    if input_batch.dim() < 3:
        raise ValueError("RiemannianDFCDiffusionStrategy expects SPD [B, n, n] input")
    C_clean = input_batch
    manifold = SPDManifold(n=C_clean.shape[-1])
    sigma = log_uniform_sigma(strategy, C_clean.shape[0], C_clean.device)
    noise = torch.randn_like(C_clean)
    noise = 0.5 * (noise + noise.transpose(-1, -2)) * sigma.view(-1, 1, 1)
    C_noisy = manifold.exp_map(C_clean, noise)
    strategy._declare_model_input(
        {"C_noisy": C_noisy, "sigma": sigma}, extra={"model_input_key": "C_noisy"}
    )
    target = -noise / sigma.view(-1, 1, 1).clamp_min(1e-6)
    return PreparedInputs(C_noisy, batch_context={"target": target, "sigma": sigma})


def noised_hrf(strategy: Any, input_batch: torch.Tensor, clean: torch.Tensor) -> PreparedInputs:
    """``clean [B, T]`` HRFs with noise added; ``input_batch`` gives the batch size and device."""
    sigma = log_uniform_sigma(strategy, input_batch.shape[0], input_batch.device)
    noise = torch.randn_like(clean)
    h_noisy = clean + sigma.view(-1, 1) * noise
    strategy._declare_model_input(
        {"h_noisy": h_noisy, "sigma": sigma}, extra={"model_input_key": "h_noisy"}
    )
    target = -noise / sigma.view(-1, 1).clamp_min(1e-6)
    return PreparedInputs(h_noisy, batch_context={"target": target, "sigma": sigma})
