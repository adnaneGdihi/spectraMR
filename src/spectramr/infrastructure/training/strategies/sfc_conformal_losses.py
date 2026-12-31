"""Step inputs, data consistency and helpers of the SFC / conformal k-space strategies."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

from .engine import PreparedInputs
from .fmri_surface_steps import log_uniform_sigma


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


def noised_target(strategy: Any, target_batch: torch.Tensor) -> PreparedInputs:
    """The target with log-uniform Gaussian noise, which the denoiser reads."""
    sigma = log_uniform_sigma(strategy, target_batch.shape[0], target_batch.device)
    noisy = target_batch + sigma.view(-1, 1, 1, 1) * torch.randn_like(target_batch)
    strategy._declare_model_input(
        {"noisy": noisy, "sigma": sigma}, extra={"model_input_key": "noisy"}
    )
    return PreparedInputs(noisy, batch_context={"target": target_batch})


def conformal_dc(
    strategy: Any, recon: torch.Tensor, input_batch: torch.Tensor, batch: Any
) -> torch.Tensor:
    """``recon`` after the hard data-consistency step in conformal coordinates."""
    device = recon.device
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
    return _complex_as_image(ifft2c(k_dc), like=recon)
