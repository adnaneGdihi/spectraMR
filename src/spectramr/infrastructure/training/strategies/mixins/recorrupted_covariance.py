"""Noise covariance and support helpers of recorrupted inference.

Split out of ``recorrupted_inference``: the raw-unit ``Sigma_n`` of a validation
batch, its ``kspace_scale`` and the per-sample acquired-column support.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.batch_types import align_scale_to_batch, read_batch_field

__all__ = ["model_unit_covariance"]


def _support(kspace: torch.Tensor) -> torch.Tensor:
    """``(B, 1, 1, W)`` bool: the phase-encode columns each sample acquired."""
    return (kspace.abs().sum(dim=(1, 2)) > 0)[:, None, None, :]


def _batch_covariance(batch_data: Any, source: str | None, like: torch.Tensor) -> torch.Tensor:
    """``(B, C, C)`` complex128 Sigma_n in raw units, from the arm's declared source."""
    from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance

    b, c = like.shape[0], like.shape[1]
    if source in (None, "none", "committed"):
        cov = single_repetition_covariance(device=like.device, dtype=torch.complex128)
        if cov.shape[-1] != c:
            raise ValueError(
                f"the committed covariance describes {cov.shape[-1]} coils, the input {c}."
            )
        return cov.expand(b, c, c)
    cov = read_batch_field(batch_data, "noise_covariance")
    if not isinstance(cov, torch.Tensor):
        raise ValueError(
            f"recorrupted inference draws from the scan's own Sigma_n ({source}) and the "
            "validation batch carries no `noise_covariance`; the M4Raw loader publishes it "
            "on the validation split of a self-calibrated arm."
        )
    cov = cov.to(device=like.device, dtype=torch.complex128).reshape(-1, c, c)
    if cov.shape[0] != b:
        cov = cov.repeat_interleave(b // cov.shape[0], dim=0)
    return cov


def _raw_covariance_and_scale(
    batch_data: Any, source: str | None, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Sigma_n in raw units [B, C, C], kspace_scale [B])`` for complex coils ``like``."""
    scale = read_batch_field(batch_data, "kspace_scale")
    if scale is None:
        raise ValueError(
            "the per-sample `kspace_scale` brings the raw-unit Sigma_n to the normalized "
            "k-space, and the batch carries none."
        )
    scale = align_scale_to_batch(scale, like.shape[0], field="kspace_scale", device=like.device)
    return _batch_covariance(batch_data, source, like), scale


def model_unit_covariance(batch_data: Any, source: str | None, like: torch.Tensor) -> torch.Tensor:
    """The R2R ``Sigma_n`` in the normalized k-space's units: raw over ``kspace_scale^2``.

    The covariance recorrupted inference draws from (``data.r2r_covariance_source``), for
    the metrics that read ``MetricContext.noise_cov``. ``like`` is complex coils.
    """
    cov, scale = _raw_covariance_and_scale(batch_data, source, like)
    return cov / scale.reshape(-1, 1, 1).to(torch.float64).square()
