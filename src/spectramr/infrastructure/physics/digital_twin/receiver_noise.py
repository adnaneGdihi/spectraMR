"""Receiver noise: the clean-anchor level and the k-space AWGN stage."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.per_sample_rng import per_sample_normal_pair
from spectramr.infrastructure.physics.snr import LEGACY_TWIN_SNR_OFFSET_DB, complex_noise_std

#: The receiver-noise clean anchor (noise cf = 0): the former 100 dB amplitude anchor in
#: power dB, so a ramped noise level realises what it did before ``power_db``.
RECEIVER_SNR_CLEAN_DB = 100.0 - LEGACY_TWIN_SNR_OFFSET_DB


def _add_receiver_noise(
    self,
    joint_kspace: torch.Tensor,
    snr_target: float | torch.Tensor | None,
    cf: float,
    dims: tuple[int, ...],
    depth: int | None = None,
) -> torch.Tensor:
    """Complex AWGN at the target SNR; ``dims`` are the axes of one sample's signal RMS.

    With ``depth`` the batch folds ``depth`` slices per subject, and the noise level is
    referenced to the subject's RMS: the receiver's thermal noise is the same for every
    slice. A per-sample ``snr_target`` is then one value per subject, ``(B,)``.
    """
    device = joint_kspace.device
    # 3h. Complex AWGN (→ Rician noise in magnitude)
    noise_cf = self._get_effective_cf("noise", cf)
    if snr_target is None:
        # Drawn on the device, so no host sync on CUDA.
        snr_target = self.snr_range[0] + torch.rand(1, device=device) * (
            self.snr_range[1] - self.snr_range[0]
        )

    # Apply progressive scaling to SNR based on noise_cf
    # High SNR (clean) -> Low SNR (corrupted).
    # If noise_cf=0, SNR=RECEIVER_SNR_CLEAN_DB (clean). If noise_cf=1, SNR=snr_target.
    #
    # The clean baseline is effectively noiseless
    # (sigma ~ 1e-5 * signal_rms), below fp16 precision; fp16-only AMP callers
    # should cap snr_target instead.
    snr_clean = RECEIVER_SNR_CLEAN_DB
    snr_target = snr_clean - noise_cf * (snr_clean - snr_target)
    snr_target = torch.as_tensor(snr_target, device=device, dtype=torch.float32)
    if depth is not None and snr_target.numel() > 1:
        subjects = joint_kspace.shape[0] // depth
        if tuple(snr_target.shape) != (subjects,):
            raise ValueError(
                f"multislice snr_target must be a scalar or one value per subject "
                f"({subjects},); got shape {tuple(snr_target.shape)}"
            )
        snr_target = snr_target.repeat_interleave(depth)
    snr_target = snr_target.reshape((-1,) + (1,) * (joint_kspace.dim() - 1))

    # One receiver noise level per sample, shared by its coils: a weakly coupled coil
    # sees the same thermal noise with less signal, not proportionally less noise.
    if depth is None:
        signal_rms = torch.sqrt(torch.mean(joint_kspace.abs() ** 2, dim=dims, keepdim=True))
    else:
        power = joint_kspace.abs().pow(2).reshape(joint_kspace.shape[0] // depth, -1)
        signal_rms = power.mean(dim=1).sqrt().repeat_interleave(depth)
        signal_rms = signal_rms.reshape((-1,) + (1,) * (joint_kspace.dim() - 1))
    noise_std = complex_noise_std(signal_rms, snr_target)
    if self._coloured_noise is not None:
        # Unit mean per-coil power times sqrt(2) std: the white draw's power, coil-correlated.
        unit = self._coloured_noise.unit(joint_kspace, dims)
        return joint_kspace + unit * (noise_std * 2**0.5)
    n_re, n_im = per_sample_normal_pair(*joint_kspace.shape, device=device)
    joint_kspace = joint_kspace + torch.complex(n_re, n_im) * noise_std
    return joint_kspace
