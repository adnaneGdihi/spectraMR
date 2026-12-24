"""Whitened guard data consistency: clamp outliers to the committed noise, blend nothing.

A blending DC layer pulls every measured bin toward ``y``. For a restorer that already
outputs the clean signal ``x``, ``y = x + n`` is the noisier of the two, so any pull
toward it adds noise. The guard leaves a prediction alone while its residual
``k_pred - y`` is consistent with the measured noise and moves only the bins where it
is not:

1. ``w = L^-1 (k_pred - y) / sigma_s`` on the measured bins (whitened, unit variance);
2. ``w'_c = w_c * min(1, c / |w_c|)`` per whitened channel;
3. ``k = y + sigma_s * L * w'``; unmeasured bins are untouched.

``L = chol(Sigma_1rep) / committed_raw_sigma()`` is the committed M4Raw covariance
(:mod:`~spectramr.infrastructure.physics.m4raw_noise`) at unit coil-mean variance, and
``sigma_s`` is the per-sample ``noise_sigma`` the diffusion strategy derives from the
batch's ``kspace_scale``, so ``sigma_s^2 L L^H`` is the normalised k-space's noise
covariance. The clamp is per whitened channel and therefore basis-dependent: the
served coil order must match the order the covariance was measured in.

``noise_basis="identity"`` is for k-space that is already whitened (``noise_sigma_source:
whitened``): ``L = I``, the isotropic disc of ``project_residual``, any coil count.
"""

from __future__ import annotations

import functools
import math
from typing import ClassVar, Literal

import torch
from torch import Tensor, nn

from spectramr.infrastructure.physics.dc_mask import align_dc_mask
from spectramr.infrastructure.physics.fft_ops import _to_complex, fft2c, ifft2c
from spectramr.infrastructure.physics.m4raw_noise import (
    committed_raw_sigma,
    single_repetition_covariance,
)
from spectramr.infrastructure.physics.residual_disc import project_residual

#: Message for the one domain the guard refuses.
LOG_SCALED_REFUSAL = (
    "whitened_guard acts on linear k-space; set data.processing.enable_log_scaling: false"
)
#: ``noise_basis`` values: the committed M4Raw factor, or ``L = I`` on whitened k-space.
NOISE_BASES = frozenset({"committed", "identity"})


@functools.cache
def _unit_cholesky() -> Tensor:
    sigma = single_repetition_covariance(device="cpu", dtype=torch.complex128)
    return torch.linalg.cholesky(sigma) / committed_raw_sigma()


def committed_unit_cholesky() -> Tensor:
    """``chol(Sigma_1rep) / committed_raw_sigma()`` as complex128 ``[C, C]``; a fresh copy."""
    return _unit_cholesky().clone()


class WhitenedGuardDataConsistency(nn.Module):
    """Per-channel whitened clamp of the measured residual to ``guard_radius`` sigmas.

    Args:
        guard_radius: ``c``, in whitened noise standard deviations; finite and > 0.
        log_scaled: The arm's ``data.processing.enable_log_scaling``; must be False.
        noise_basis: ``committed`` whitens by the committed M4Raw factor (four coils);
            ``identity`` clamps each coil of already-whitened k-space isotropically.

    Raises:
        ValueError: on a non-positive or non-finite radius, log-scaled k-space, or an
            unknown ``noise_basis``.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    def __init__(
        self,
        *,
        guard_radius: float,
        log_scaled: bool,
        noise_basis: Literal["committed", "identity"] = "committed",
    ) -> None:
        super().__init__()
        if log_scaled:
            raise ValueError(LOG_SCALED_REFUSAL)
        if noise_basis not in NOISE_BASES:
            raise ValueError(f"noise_basis={noise_basis!r} is not one of {sorted(NOISE_BASES)}.")
        self.noise_basis = noise_basis
        radius = float(guard_radius)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"guard_radius must be a finite float > 0, got {guard_radius!r}.")
        self.guard_radius = radius
        self.log_scaled = False
        self.eps = 1e-8
        if noise_basis == "committed":
            unit = committed_unit_cholesky()
            self.register_buffer("unwhiten", unit.to(torch.complex64), persistent=False)
            self.register_buffer("whiten", torch.linalg.inv(unit).to(torch.complex64), persistent=False)
        else:
            self.register_buffer("unwhiten", None, persistent=False)
            self.register_buffer("whiten", None, persistent=False)
        self.register_buffer("_last_bind_fraction", torch.zeros(()), persistent=False)

    def forward(
        self,
        img_pred: Tensor,
        measured_kspace: Tensor,
        mask: Tensor,
        *,
        is_kspace_domain: bool,
        noise_sigma: Tensor | float | None = None,
        acs_mask: Tensor | None = None,
        sensitivity_maps: Tensor | None = None,
    ) -> Tensor:
        """Clamp the measured bins of ``img_pred``; same layout in as out.

        ``img_pred`` and ``measured_kspace`` are complex ``[B, C, H, W]`` or real
        ``[B, 2C, H, W]`` with interleaved Re/Im. ``noise_sigma`` is the per-sample
        ``[B]`` complex noise std ``sigma_s`` in the k-space's units.
        """
        del acs_mask, sensitivity_maps  # coil-wise clamp: no SENSE operator
        if noise_sigma is None:
            raise ValueError(
                "whitened_guard needs the per-sample noise_sigma that "
                "physics.data_consistency.noise_sigma_source: committed or whitened "
                "supplies; this DC call received none."
            )
        is_complex_input = torch.is_complex(img_pred)
        if not is_complex_input and img_pred.shape[1] % 2 != 0:
            raise ValueError(
                f"whitened_guard needs complex or Re/Im-interleaved k-space, got {img_pred.shape[1]} "
                "real channels."
            )
        x = img_pred if is_complex_input else torch.complex(img_pred[:, 0::2], img_pred[:, 1::2])
        # Half-precision input is promoted: the whitening and the FFT run in complex64.
        x = _to_complex(x).to(torch.promote_types(x.dtype, torch.complex64))
        k_pred = x if is_kspace_domain else fft2c(x)
        y = measured_kspace
        if not torch.is_complex(y):
            y = torch.complex(y[:, 0::2], y[:, 1::2])
        y = y.to(k_pred.dtype)

        sigma = torch.as_tensor(noise_sigma, device=k_pred.device).to(k_pred.real.dtype)
        radius = self.guard_radius * sigma.reshape(-1, 1, 1, 1)
        # Per channel: P(|w_c| > 3) = e^-9 ~ 1.2e-4 on noise, where a coil-vector norm binds ~2 %.
        k_proj, bind = project_residual(
            k_pred, y, radius, unwhiten=self.unwhiten, whiten=self.whiten, eps=self.eps
        )
        measured = align_dc_mask(mask, k_pred.shape[-3]).to(k_pred.device).bool()
        k_out = torch.where(measured, k_proj, k_pred)

        with torch.no_grad():
            measured = measured.expand_as(bind)
            # Measured channel-bins, structural zeros included; device-side, no host read.
            hits = (bind & measured).sum().float()
            self._last_bind_fraction.copy_(hits / measured.sum().clamp_min(1).float())

        if not is_kspace_domain:
            k_out = ifft2c(k_out)
        if is_complex_input:
            return k_out.to(img_pred.dtype)
        return torch.stack([k_out.real, k_out.imag], dim=2).flatten(1, 2).to(img_pred.dtype)


__all__ = ["LOG_SCALED_REFUSAL", "NOISE_BASES", "WhitenedGuardDataConsistency", "committed_unit_cholesky"]
