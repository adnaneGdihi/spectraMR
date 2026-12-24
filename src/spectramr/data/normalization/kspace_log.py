"""The ``log1p`` compression of k-space and magnitude, and its clamped inverse."""

from __future__ import annotations

import math

import torch

from spectramr.core.native_extension import extension_submodule

_dispatch = extension_submodule(
    "the k-space log compression runs transform:unary through the extension", "dispatch", ("op",)
)


def _unary(x: torch.Tensor, op: str, torch_op: callable, **kw: float) -> torch.Tensor:
    """``transform:unary`` (host kernel on CPU) for a graph-free float tensor, else ``torch_op``."""
    if x.dtype in (torch.float32, torch.float64) and not (torch.is_grad_enabled() and x.requires_grad):
        return _dispatch.op("transform:unary", x.detach(), op=op, **kw)
    return torch_op(x)


def interleaved_pairs(data: torch.Tensor, channel_dim: int) -> tuple[int, int]:
    """``(pre, post)``: real/imag interleaved along ``channel_dim`` read as ``(pre, 2, post)``.

    Raises when the channel count is odd, as the log rescale always has.
    """
    cd = channel_dim % data.ndim
    n = data.shape[cd]
    if n % 2 != 0:
        raise ValueError(
            f"real-stacked complex data needs an even channel count, got {n} along dim {cd}."
        )
    return (n // 2) * math.prod(data.shape[:cd]), math.prod(data.shape[cd + 1 :])


def _log_magnitude_rescale(
    data: torch.Tensor,
    func: callable,
    channel_dim: int,
    eps: float,
) -> torch.Tensor:
    """Apply a positive scalar magnitude map ``func`` while preserving phase.

    Multiplies the complex value by ``func(|k|) / |k|`` so the magnitude
    becomes ``func(|k|)`` and the phase is untouched (the factor is a
    non-negative real scalar). Handles native-complex tensors and
    real-stacked **interleaved** ``[..., R0, I0, R1, I1, ...]`` layouts along
    ``channel_dim`` (the convention used by ``compute_magnitude`` and the
    k-space generators).
    """
    if torch.is_complex(data):
        mag = data.abs()
        factor = func(mag) / mag.clamp_min(eps)
        return data * factor

    cd = channel_dim % data.ndim
    interleaved_pairs(data, channel_dim)  # raises on an odd channel count
    n = data.shape[cd]
    # View the interleaved pairs as a (..., n/2, 2, ...) axis: real and imag are
    # strided views, and the scaled pairs fold back to the original layout.
    pairs = data.unflatten(cd, (n // 2, 2))
    real = pairs.select(cd + 1, 0)
    imag = pairs.select(cd + 1, 1)
    mag = torch.sqrt(real * real + imag * imag + eps)
    factor = func(mag) / mag.clamp_min(eps)
    return (pairs * factor.unsqueeze(cd + 1)).reshape(data.shape)


def compress_kspace_log(
    data: torch.Tensor,
    channel_dim: int = 0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Phase-preserving log1p magnitude compression for k-space.

    k-space has a ~200x dynamic range (the DC term dwarfs the periphery),
    which a CNN cannot represent — left raw, the network squashes the range
    and produces a centre "DC blob" after IFFT. This maps the magnitude
    ``m -> log1p(m)`` while preserving phase, compressing the range to a
    CNN-friendly scale. Invert with :func:`decompress_kspace_log`.

    Intended to run **after** percentile normalization (``k / scale``) so the
    log operates on a unit-ish magnitude. See ``KSpaceNormalizationTransform``.

    Args:
        data: Complex or real-stacked interleaved k-space.
        channel_dim: Channel axis for real-stacked input (real/imag
            interleaved). Ignored for native-complex tensors.
        eps: Numerical-stability floor.
    """
    return _log_magnitude_rescale(data, compress_magnitude_log, channel_dim, eps)


# ``expm1`` overflows float32 at an argument of ~88.7 (``ln(FLT_MAX)``). A
# diverged or under-trained model can emit a *compressed* |k| far above that
# (the kernelized-attention arm reached ~1750 at iter 1000), so an un-clamped
# ``expm1`` returns ``inf`` -> ``inf * scale`` -> ``NaN`` that poisons EVERY
# validation metric and makes EarlyStopping pick "best" on ``NaN``. Physical
# compressed magnitudes are <= ~6 (``log1p`` of a few hundred), so a 30.0
# ceiling (``expm1(30) ~ 1e13``) never touches legitimate data and keeps the
# compress->decompress round-trip exact, while turning a pathological blow-up
# into an honestly-bad *finite* score. Applied symmetrically to pred + target.
DECOMPRESS_MAGNITUDE_CEILING = 30.0


def compress_magnitude_log(magnitude: torch.Tensor) -> torch.Tensor:
    """``log1p`` of a non-negative modulus: the magnitude half of :func:`compress_kspace_log`."""
    return _unary(magnitude, "log1p", torch.log1p)


def decompress_magnitude_log(
    magnitude: torch.Tensor, max_compressed_magnitude: float = DECOMPRESS_MAGNITUDE_CEILING
) -> torch.Tensor:
    """``expm1`` of a compressed modulus under the ceiling :func:`decompress_kspace_log` applies."""
    capped = _unary(
        magnitude, "clamp", lambda m: m.clamp(max=max_compressed_magnitude), b=max_compressed_magnitude
    )
    return _unary(capped, "expm1", torch.expm1)


def decompress_kspace_log(
    data: torch.Tensor,
    channel_dim: int = 0,
    eps: float = 1e-8,
    max_compressed_magnitude: float = DECOMPRESS_MAGNITUDE_CEILING,
) -> torch.Tensor:
    """Inverse of :func:`compress_kspace_log` (maps magnitude ``m -> expm1(m)``).

    Apply this before any IFFT / metric / visualization that needs physical
    k-space, then multiply by the stored ``kspace_scale`` to undo the
    percentile normalization.

    Args:
        data: Complex or real-stacked interleaved compressed k-space.
        channel_dim: Channel axis for real-stacked input. Ignored for complex.
        eps: Numerical-stability floor.
        max_compressed_magnitude: Ceiling on the compressed magnitude fed to
            ``expm1`` (see :data:`DECOMPRESS_MAGNITUDE_CEILING`). Guards against
            ``inf``/``NaN`` when a model emits a pathologically large |k|; set
            above any physical value so legitimate data is untouched.
    """

    def _clamped_expm1(mag: torch.Tensor) -> torch.Tensor:
        return decompress_magnitude_log(mag, max_compressed_magnitude)

    return _log_magnitude_rescale(data, _clamped_expm1, channel_dim, eps)
