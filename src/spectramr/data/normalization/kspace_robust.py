"""The robust k-space normaliser and its inverse: the native ``norm:kspace_*`` ops with the host scale rules."""

from __future__ import annotations

import numpy as np
import torch

from spectramr.core import native_extension
from spectramr.core.device_backend.cpu import CpuBackend
from spectramr.data.normalization.image_math import magnitude_pairs, scalar_like, working_input
from spectramr.data.normalization.kspace_log import DECOMPRESS_MAGNITUDE_CEILING, interleaved_pairs

_op = native_extension.op("data.normalization runs the norm:kspace_* ops through the extension")


def _log_pairs(data: torch.Tensor, channel_dim: int, log_scaling: bool) -> tuple[int, int] | None:
    """The log step's ``(pre, post)`` pairs along ``channel_dim``; ``None`` unless it runs on real data."""
    return interleaved_pairs(data, channel_dim) if log_scaling and not data.is_complex() else None


def _host_scalar(scale: torch.Tensor | float, data: torch.Tensor) -> float:
    """A CPU scale as the one number the native op reads; a CUDA ``data`` keeps its tensor scale."""
    if data.device.type != CpuBackend.device_type:
        return scale
    if torch.is_tensor(scale) and scale.numel() != 1:
        raise ValueError(
            f"a k-space scale is one number, got shape {tuple(scale.shape)}; "
            "the native normaliser has no per-channel scale."
        )
    return float(scale)


def _row_scales(scale: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
    """A ``[N, 1, ...]`` scale as ``[N]``, one per row of ``data``; any other shape raises."""
    if scale.shape[0] != data.shape[0] or scale[0].numel() != 1:
        raise ValueError(
            f"a k-space scale is one number or one per row, got shape {tuple(scale.shape)} "
            f"for data {tuple(data.shape)}."
        )
    return scale.reshape(-1)


def _host_f32_scale(scale: torch.Tensor | float, data: torch.Tensor) -> float:
    """:func:`_host_scalar` for the op that reads the scale as float32; a double that is not one raises."""
    value = _host_scalar(scale, data)
    wide = data.dtype in (torch.float64, torch.complex128)
    if (
        isinstance(value, float)
        and wide
        and torch.is_tensor(scale)
        and scale.dtype == torch.float64
        and float(np.float32(value)) != value
    ):
        raise ValueError(
            f"the host k-space normaliser reads a scale as float32 and {value!r} is not one; "
            "pass the float32 scale the percentile produced."
        )
    return value


def normalize_kspace_robust(
    data: torch.Tensor,
    *,
    percentile: float = 0.99,
    log_scaling: bool = False,
    scale: torch.Tensor | float | None = None,
    channel_dim: int = 0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SSOT robust k-space normalization (percentile divide + optional log).

    This is the single entry point every k-space normalizer must call —
    ``KSpaceNormalizationTransform``, ``FastMRISubjectBuilder._normalize_kspace``,
    and ``M4RawRepetitionDataset`` previously each rolled their own copy
    (an SSOT violation that let ``log_scaling`` silently no-op in some paths).

    Steps:

    1. Divide by a robust scale (``percentile``-th quantile of the magnitude),
       which brings the bulk of k-space to ~unit scale but leaves the DC term
       far above 1 (a ~200x dynamic range).
    2. If ``log_scaling``, apply phase-preserving ``log1p`` magnitude
       compression (:func:`compress_kspace_log`) to tame that range to ~20x —
       the step that prevents the network from squashing its output into a
       centre "DC blob".

    Args:
        data: Complex or real-stacked interleaved k-space.
        percentile: Quantile in ``(0, 1]`` for the robust scale. Ignored if
            ``scale`` is supplied.
        log_scaling: Apply log1p magnitude compression after the divide.
        scale: Pre-computed scale (e.g. a centre-patch quantile). When ``None``
            the whole-tensor quantile is used.
        channel_dim: Channel axis for real-stacked input (real/imag
            interleaved); ignored for native-complex tensors.
        eps: Numerical-stability floor.

    Returns:
        ``(normalized, scale)``. Invert exactly with
        :func:`denormalize_kspace_robust` (pass the same ``log_scaling``).
    """
    data = working_input(data)
    host_scale = None if scale is None else _host_f32_scale(scale, data)
    out, stats = _op(
        "norm:kspace_normalize",
        data,
        percentile=percentile,
        log_scaling=log_scaling,
        scale=host_scale,
        pairs=magnitude_pairs(data),
        log_pairs=_log_pairs(data, channel_dim, log_scaling),
        eps=eps,
    )
    if scale is None:
        return out, scalar_like(stats["scale"], data)
    return out, scale if torch.is_tensor(scale) else scalar_like(scale, data)


def denormalize_kspace_robust(
    data: torch.Tensor,
    scale: torch.Tensor | float,
    *,
    log_scaling: bool = False,
    channel_dim: int = 0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact inverse of :func:`normalize_kspace_robust`.

    Decompress (when ``log_scaling``) then multiply by ``scale``. Apply at the
    k-space -> image boundary (validation metrics, visualization, inference
    writing) for predictions *and* targets, so the whole pipeline — input,
    prediction, and output — lives in the same (compressed) domain and the
    scales stay consistent.

    ``scale`` is one number, or one per leading row (``[N, 1, ...]``, a batch's
    ``kspace_scale``); each row is then inverted by the native op with its own scale.
    """
    if torch.is_tensor(scale) and scale.numel() != 1:
        rows = _row_scales(scale, data)
        return torch.cat(
            [
                denormalize_kspace_robust(
                    data[i : i + 1],
                    rows[i],
                    log_scaling=log_scaling,
                    channel_dim=channel_dim,
                    eps=eps,
                )
                for i in range(rows.numel())
            ]
        )
    out, _ = _op(
        "norm:kspace_denormalize",
        working_input(data),
        scale=_host_scalar(scale, data),
        log_scaling=log_scaling,
        pairs=_log_pairs(data, channel_dim, log_scaling),
        eps=eps,
        ceiling=DECOMPRESS_MAGNITUDE_CEILING,
    )
    return out
