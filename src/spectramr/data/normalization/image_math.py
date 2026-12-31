"""Image-domain normalization math: magnitude, percentile, z-score and min-max scaling, and the
strategy dispatcher."""

from __future__ import annotations

import math

import torch

from spectramr.core import native_extension
from spectramr.data.normalization.strategy import NormalizationConfig, NormalizationStrategy
from spectramr.data.stage_common.volume_ops import working

_op = native_extension.op("data.normalization runs the norm:* ops through the extension")


def _layout(data: torch.Tensor) -> tuple[str, int, int] | None:
    """``(layout, pre, post)``: how real ``data`` reads as ``(pre, 2, post)`` real/imag pairs, or ``None``.

    Channel-position layouts come BEFORE the trailing-dim one: a ``[1, 2, 2, 2]`` tensor matches
    both ``shape[1] == 2`` and ``shape[-1] == 2``, and splitting on the spatial axis would be wrong.
    The trailing layout is only safe for low-rank tensors, where channel ambiguity is impossible.
    """
    shape, ndim = data.shape, data.ndim
    if ndim >= 3 and shape[1] == 2:
        return "channel", shape[0], math.prod(shape[2:])
    if ndim >= 2 and shape[0] == 2:
        return "leading", 1, math.prod(shape[1:])
    if ndim <= 2 and shape[-1] == 2:
        return "trailing", data.numel() // 2, 1
    if ndim >= 3 and shape[0] % 2 == 0:
        return "stacked", shape[0] // 2, math.prod(shape[1:])
    return None


def _split_stacked(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    view = data.view(data.shape[0] // 2, 2, *data.shape[1:])
    return view[:, 0:1], view[:, 1:2]


# One entry per layout name :func:`_layout` returns.
_REAL_IMAG_SPLIT = {
    "channel": lambda d: (d[:, 0:1], d[:, 1:2]),
    "leading": lambda d: (d[0:1], d[1:2]),
    "trailing": lambda d: (d[..., 0:1], d[..., 1:2]),
    "stacked": _split_stacked,
}


def compute_magnitude(
    data: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute magnitude from complex or stacked real/imag tensor.

    Handles multiple layouts:
    * Native complex (``data.is_complex()``) — ``torch.abs(data)``.
    * Stacked real/imag with second dim == 2 (e.g., [B, 2, H, W]).
    * Stacked real/imag with first dim == 2 (e.g., [2, H, W]).
    * Last dim is 2 (e.g., [N, 2]), low-rank only.
    * Channel-stacked (C*2, H, W) — reshaped to (C, 2, H, W).

    Args:
        data: Input tensor.
        eps: Stability constant added inside ``sqrt``.

    Returns:
        Magnitude tensor.
    """
    if torch.is_complex(data):
        return torch.abs(data)
    layout = _layout(data)
    if layout is None:
        return torch.abs(data)  # real-valued fallback
    re, im = _REAL_IMAG_SPLIT[layout[0]](data)
    return torch.sqrt(re**2 + im**2 + eps)


def magnitude_pairs(data: torch.Tensor) -> tuple[int, int] | None:
    """The ``(pre, post)`` real/imag pairing :func:`compute_magnitude` reads ``data`` as, or ``None``.

    ``data`` is ``(pre, 2, post)`` in the stacked layouts, which the native ``norm:*`` ops take as
    ``pairs``; ``None`` is complex or the real-valued fallback.
    """
    layout = None if torch.is_complex(data) else _layout(data)
    return None if layout is None else layout[1:]


def working_input(data: torch.Tensor) -> torch.Tensor:
    """``data`` in the precision the norm ops compute in; complex passes, held precisions raise."""
    return data if data.is_complex() else working(data, "normalize_percentile")


def scalar_like(
    value: float | torch.Tensor, data: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """A host entry's statistic as a 0-d ``dtype`` tensor on ``data``'s device; a CUDA one already is."""
    return torch.as_tensor(value, dtype=dtype, device=data.device)


def normalize_percentile(
    data: torch.Tensor,
    percentile: float = 0.99,
    eps: float = 1e-8,
    out_range: tuple[float, float] = (0.0, 1.0),
    clamp: bool = True,
    min_scale: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Robust percentile normalization preserving phase.

    Divides *data* by the *percentile*-th quantile of its magnitude,
    then optionally rescales + clamps to *out_range*.

    Args:
        data: Input tensor (complex, stacked, or real).
        percentile: Quantile in ``(0, 1]`` for robust max.
        eps: Numerical stability constant.
        out_range: ``(min, max)`` output range after scaling.
        clamp: Hard-clamp output to *out_range*.
        min_scale: Minimum allowed scale to prevent noise amplification.

    Returns:
        ``(normalized_data, scale)`` where *scale* is the quantile value
        used.  Call ``denormalize_percentile(normalized, scale)`` to invert.
    """
    data = working_input(data)
    normalized, stats = _op(
        "norm:percentile",
        data,
        percentile=percentile,
        eps=eps,
        out_range=tuple(out_range),
        clamp=clamp,
        min_scale=min_scale,
        pairs=magnitude_pairs(data),
    )
    return normalized, scalar_like(stats["scale"], data)


def percentile_scale(data: torch.Tensor, percentile: float) -> torch.Tensor:
    """The scale :func:`normalize_percentile` divides ``data`` by, for a target scaled elsewhere."""
    return normalize_percentile(data, percentile=percentile, clamp=False)[1]


def denormalize_percentile(
    data: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Inverse of ``normalize_percentile``.

    Args:
        data: Normalized tensor.
        scale: Scale factor returned by ``normalize_percentile``.

    Returns:
        Data in original physical scale.
    """
    return data * scale


def normalize_zscore(
    data: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Z-score normalization (zero-mean, unit-std).

    Args:
        data: Input tensor.
        eps: Stability constant added to std.

    Returns:
        ``(normalized_data, (mean, std))`` tuple.
    """
    normalized, stats = _op("norm:zscore", data, eps=eps)
    return normalized, (scalar_like(stats["mean"], data, data.dtype), scalar_like(stats["std"], data, data.dtype))


def normalize_minmax(
    data: torch.Tensor,
    out_range: tuple[float, float] = (0.0, 1.0),
    eps: float = 1e-8,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Min-max rescaling.

    Maps ``[data.min(), data.max()]`` → ``out_range``.

    Args:
        data: Input tensor.
        out_range: ``(min, max)`` output range.
        eps: Stability constant for near-constant tensors.

    Returns:
        ``(normalized_data, (min_val, max_val))`` tuple.  If the input
        range is near-zero the data is returned unchanged with
        ``(0, 1)`` as dummy stats.
    """
    scaled, stats = _op("norm:minmax", data, out_range=tuple(out_range), eps=eps)
    return scaled, (scalar_like(stats["min"], data, data.dtype), scalar_like(stats["max"], data, data.dtype))


def normalize_tensor(
    data: torch.Tensor,
    config: NormalizationConfig,
) -> torch.Tensor:
    """Apply normalization according to *config*.

    Convenience dispatcher that routes to the appropriate core function.

    Args:
        data: Input tensor.
        config: ``NormalizationConfig`` specifying strategy + params.

    Returns:
        Normalized tensor.  (Statistics are discarded — use the core
        functions directly when you need scale / stats for denormalization.)

    Raises:
        ValueError: If *config.strategy* is unrecognised.
    """
    if config.strategy is NormalizationStrategy.NONE:
        return data

    if config.strategy is NormalizationStrategy.PERCENTILE:
        normalized, _scale = normalize_percentile(
            data,
            percentile=config.percentile,
            eps=config.eps,
            out_range=config.out_range,
            clamp=config.clamp,
            min_scale=config.min_scale,
        )
        return normalized

    if config.strategy is NormalizationStrategy.ZSCORE:
        normalized, _stats = normalize_zscore(data, eps=config.eps)
        return normalized

    if config.strategy is NormalizationStrategy.MINMAX:
        normalized, _stats = normalize_minmax(data, out_range=config.out_range, eps=config.eps)
        return normalized

    raise ValueError(f"Unknown normalization strategy: {config.strategy}")
