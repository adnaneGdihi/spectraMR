"""Loss bodies and helpers of the SFC / conformal k-space strategies.

Split out of ``sfc_conformal_kspace_strategies``: the two strategy classes stay there
and delegate their ``_compute_losses_impl`` here with themselves as ``strategy``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c


def _inline_weight(declared: dict[str, float], name: str, spelling: str, owner: str) -> float:
    """The declared weight of an inline term; an undeclared term cannot be weighted."""
    weight = declared.get(name)
    if weight is None:
        raise ValueError(
            f"{owner} computes an inline {spelling} term whose weight lives on "
            f"losses.image_losses: declare `- {{name: {spelling}, weight: <w>}}`."
        )
    return float(weight)


def _image_as_complex(t: torch.Tensor) -> torch.Tensor:
    """Real-stacked (re, im) channel pairs -> complex; a single real channel gets zero imag."""
    if torch.is_complex(t):
        return t
    if t.shape[1] == 1:
        return torch.complex(t, torch.zeros_like(t))
    if t.shape[1] % 2:
        msg = f"cannot pair {t.shape[1]} real channels into (re, im)."
        raise ValueError(msg)
    return torch.complex(t[:, 0::2], t[:, 1::2])


def _complex_as_image(z: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`_image_as_complex` for a tensor laid out like ``like``."""
    if torch.is_complex(like):
        return z
    if like.shape[1] == 1:
        return z.real
    out = torch.empty_like(like)
    out[:, 0::2], out[:, 1::2] = z.real, z.imag
    return out


def adaptive_sfc_terms(
    strategy: Any, input_batch: torch.Tensor, target_batch: torch.Tensor
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The ``adaptive_sfc_hssc`` terms ``(out, recon)``: L1 recon plus the Beltrami and trajectory terms."""
    if strategy.sfc is None:
        recon = strategy.generator_model(input_batch)
        recon_loss = F.l1_loss(recon, target_batch)
        out = {
            "g_total_loss": strategy._live_loss_weight("l1") * recon_loss,
            "adaptive_sfc_recon": recon_loss.detach(),
        }
    else:
        sfc_out = strategy._scan_order(input_batch)
        recon = strategy.generator_model(input_batch, **strategy._order_kwargs(sfc_out, soft=True))
        recon_loss = F.l1_loss(recon, target_batch)
        beltrami_reg = sfc_out["mu"].abs().pow(2).mean()
        traj_smooth = (
            sfc_out["phi"].diff(dim=-1).abs().mean() + sfc_out["phi"].diff(dim=-2).abs().mean()
        ) * 0.5
        out = {
            "g_total_loss": strategy._live_loss_weight("l1") * recon_loss
            + strategy.lambda_mu * beltrami_reg
            + strategy.lambda_traj * traj_smooth,
            "adaptive_sfc_recon": recon_loss.detach(),
            "adaptive_sfc_beltrami_reg": beltrami_reg.detach(),
            "adaptive_sfc_trajectory_smoothness": traj_smooth.detach(),
        }
    return out, recon


def conformal_diffusion_terms(
    strategy: Any, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The ``conformal_diffusion_recon`` terms ``(out, recon)``: DSM with a hard conformal DC step."""
    device = target_batch.device
    b = target_batch.shape[0]
    log_lo, log_hi = (
        torch.tensor(strategy.sigma_min, device=device).log(),
        torch.tensor(strategy.sigma_max, device=device).log(),
    )
    sigma = (log_lo + torch.rand(b, device=device) * (log_hi - log_lo)).exp()
    noisy = target_batch + sigma.view(-1, 1, 1, 1) * torch.randn_like(target_batch)
    strategy._declare_model_input(
        {"noisy": noisy, "sigma": sigma}, extra={"model_input_key": "noisy"}
    )
    recon = strategy.generator_model(noisy)
    batch = kwargs.get("batch", {})
    mask = batch.get("mask")
    jac = batch.get("conformal_jacobian")
    if not (isinstance(mask, torch.Tensor) and isinstance(jac, torch.Tensor)):
        # Fail loud, do NOT warn-and-run-plain-MSE. The conformal
        # data-consistency projection IS this strategy's method claim;
        # without 'mask' + 'conformal_jacobian' the loss is an ordinary
        # Gaussian-denoising MSE and the "conformal" paradigm is inert
        # (pitfall #16 — the run smoke-PASSes while measuring nothing).
        # The keys are populated by the SFCConformalFMRIKeysWrapper when the
        # arm sets ``data.expose_conformal_jacobian: true`` and threads the
        # sampling mask through the DataPipelineDirector batch.
        raise ValueError(
            "ConformalDiffusionReconStrategy requires 'mask' and "  # noqa: UP031
            "'conformal_jacobian' in the batch to run the conformal "
            "data-consistency step; got mask=%s, conformal_jacobian=%s. "
            "Set `data.expose_conformal_jacobian: true` and thread the "
            "sampling mask through the pipeline." % (type(mask).__name__, type(jac).__name__)
        )
    # The mask lives in k-space; the batch tensors are images, so DC runs on their fft2c.
    k_dc = strategy.dc(
        fft2c(_image_as_complex(recon)),
        y_tilde=fft2c(_image_as_complex(input_batch)),
        mask=mask.to(device),
        conformal_jacobian=jac.to(device),
    )
    recon = _complex_as_image(ifft2c(k_dc), like=recon)
    loss = F.mse_loss(recon, target_batch)
    out = {
        "g_total_loss": strategy._live_loss_weight("l2") * loss,
        "conformal_diffusion_dsm": loss.detach(),
    }
    return out, recon
