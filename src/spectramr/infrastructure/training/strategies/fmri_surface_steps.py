"""Loss bodies of the fMRI surface strategies, moved out of the class file."""
# ruff: noqa: N806

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.manifolds.spd_manifold import (
    SPDManifold,
)
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.cortical_flatten import (
    disk_laplacian,
    flatten_pair_to_disk,
)
from spectramr.infrastructure.training.strategies.loss_folding import scheduled_overrides
from spectramr.infrastructure.training.strategies.loss_folding_apply import (
    fold_builder_image_losses,
)

logger = logging.getLogger(__name__)


def cortical_losses(
    self: Any,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    epoch: int,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    del epoch
    batch = kwargs.get("batch", {})
    x_disk, y_disk = flatten_pair_to_disk(
        input_batch,
        target_batch,
        read_batch_field(batch, "cortex_flatten_grid"),
        type(self).__name__,
    )
    recon = self.generator_model(x_disk)
    recon_loss = F.l1_loss(recon, y_disk)
    u = batch.get("conformal_factor")
    if isinstance(u, torch.Tensor):
        u = u.to(input_batch.device)
        curv = (
            (disk_laplacian(recon) - torch.exp(-2.0 * u) * disk_laplacian(y_disk))
            .pow(2)
            .mean()
        )
    else:
        curv = (disk_laplacian(recon) - disk_laplacian(y_disk)).pow(2).mean()
    out = {
        "g_total_loss": self._live_loss_weight("l1") * recon_loss + self.lambda_curv * curv,
        "cortical_fmri_recon": recon_loss.detach(),
        "cortical_fmri_conformal_curvature": curv.detach(),
    }
    aux = fold_builder_image_losses(
        getattr(self.env, "losses", None),
        self._weight_table,
        scheduled_overrides(self),
        recon,
        y_disk,
        out,
        inline_managed=self.inline_losses,
        iteration=resolve_loop_iteration(self),
    )
    if aux is not None:
        out["g_total_loss"] = out["g_total_loss"] + aux
    return out


def _log_uniform_sigma(self: Any, b: int, device: torch.device) -> torch.Tensor:
    """``b`` noise levels, log-uniform in ``[sigma_min, sigma_max]``."""
    # ``full`` fills on the device; ``torch.tensor(..., device=)`` copies from the host and waits.
    log_lo = torch.full((), self.sigma_min, device=device).log()
    log_hi = torch.full((), self.sigma_max, device=device).log()
    return (log_lo + torch.rand(b, device=device) * (log_hi - log_lo)).exp()


def riemannian_losses(
    self: Any,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    epoch: int,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    del epoch
    if input_batch.dim() < 3:
        raise ValueError("RiemannianDFCDiffusionStrategy expects SPD [B, n, n] input")
    C_clean = input_batch
    n = C_clean.shape[-1]
    device = C_clean.device
    manifold = SPDManifold(n=n)
    b = C_clean.shape[0]
    sigma = _log_uniform_sigma(self, b, device)
    # Sample a symmetric noise tangent, exp-map it onto the manifold.
    noise = torch.randn_like(C_clean)
    noise = 0.5 * (noise + noise.transpose(-1, -2)) * sigma.view(-1, 1, 1)
    C_noisy = manifold.exp_map(C_clean, noise)
    # (Removed a dead ``use_cayley`` knob that gated a discarded
    # ``cayley_transform(C_noisy)`` whose result never entered the score or
    # loss — flipping it changed nothing, pitfall #15.)
    # Generator returns a symmetric tangent score.
    self._declare_model_input(
        {"C_noisy": C_noisy, "sigma": sigma}, extra={"model_input_key": "C_noisy"}
    )
    score = self.generator_model(C_noisy, sigma)
    target_score = -noise / sigma.view(-1, 1, 1).clamp_min(1e-6)
    loss = F.mse_loss(score, target_score)
    return {
        "g_total_loss": loss,
        "riemannian_dfc_dsm": loss.detach(),
    }


def hrf_losses(
    self: Any,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    epoch: int,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    del epoch
    # input_batch[B, T] is a noisy HRF observation, target a clean canonical HRF.
    device = input_batch.device
    b = input_batch.shape[0]
    sigma = _log_uniform_sigma(self, b, device)
    noise = torch.randn_like(target_batch)
    h_noisy = target_batch + sigma.view(-1, 1) * noise
    self._declare_model_input(
        {"h_noisy": h_noisy, "sigma": sigma}, extra={"model_input_key": "h_noisy"}
    )
    score = self.generator_model(h_noisy, sigma)
    if score.dim() == 3:
        score = score.squeeze(1)
    target_score = -noise / sigma.view(-1, 1).clamp_min(1e-6)
    dsm = F.mse_loss(score, target_score)
    # (Removed a dead Beltrami ``tau_reg`` term: it built ``raw =
    # torch.zeros(...)`` so the constraint output was a non-learnable
    # constant and ``tau_reg`` was identically 0 with no gradient path —
    # ``1e-3 * 0`` contributed nothing. The ``tau_eps`` knob that fed it was
    # likewise a no-op. pitfall #15 / dead loss term.)
    return {
        "g_total_loss": dsm,
        "hrf_diffusion_dsm": dsm.detach(),
    }
