r"""Unified FFT Operations Module
============================

Centralized FFT operations for MRI reconstruction with multi-coil support.
Consolidates all FFT-related functionality from physics modules.

.. math::

    X[k] = \sum_{n=0}^{N-1} x[n] e^{-i 2\pi k n / N}
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
from torch.autograd import forward_ad as _forward_ad

from spectramr.core.compile_fences import dynamo_disable
from spectramr.core.fp32_precision import autocast_off
from spectramr.core.native_extension import extension_for

from . import coil_native
from .coil_sensitivity import coil_combine_sense

logger = logging.getLogger(__name__)

_native = extension_for("the centred FFT on CPU tensors", ("fft2c_into", "ifft2c"))


def _host_fft_serves(x: torch.Tensor) -> bool:
    """The host kernel takes CPU tensors with no autograd graph; CUDA and graphs stay on torch.fft."""
    if torch._C._functorch.maybe_current_level() is not None or _forward_ad._current_level >= 0:
        return False  # torch.func and forward-AD transforms need the traced torch.fft ops
    return x.device.type == "cpu" and not (torch.is_grad_enabled() and x.requires_grad)


def _to_complex(x: torch.Tensor, *, strict: bool = False) -> torch.Tensor:
    """Ensure a tensor is complex dtype.

    Accepts:
    - complex tensors (returned unchanged)
    - real tensors with last dim==2 encoding (real, imag) -> view_as_complex
    - real tensors [B, 2, H, W] where 2 is real/imag channels
    - real tensors -> cast to complex with zero imaginary part (unless strict=True)

    Args:
        x: Input tensor to convert to complex.
        strict: If True, raises ValueError for pure real tensors that cannot be
            unambiguously converted to complex. Use strict=True in physics-critical
            code paths to catch bugs where complex inputs are expected but real
            provided. Default False for backward compatibility.

    Returns:
        Complex tensor.

    Raises:
        ValueError: If strict=True and input is a pure real tensor without
            explicit real/imag encoding.

    Example:
        >>> # Normal usage (backward compatible)
        >>> img = _to_complex(real_tensor)  # complex64 (complex128 for float64) with zero imag
        >>>
        >>> # Strict mode for physics-critical code
        >>> kspace = _to_complex(data, strict=True)  # Raises if not properly encoded
    """
    if torch.is_complex(x):
        return x

    # [FIX] Prioritize last-dim real/imag encoding (view-as-real format)
    # This prevents misinterpreting 5D tensors [B, C, H, W, 2] as interleaved
    # when the spatial dimension (H or W) is even.
    if x.shape[-1] == 2:
        return torch.view_as_complex(x.contiguous())

    # CRITICAL: Handle [..., C, H, W] where C is even (real/imag interleaved)
    # This is the PyTorch CNN standard format for complex data in this project
    if x.ndim >= 3 and x.shape[-3] % 2 == 0:
        # Extract real and imaginary parts
        # Assuming interleaved format: [R1, I1, R2, I2, ...]
        shape = list(x.shape)
        C = shape[-3]
        spatial_dims = shape[-2:]
        batch_dims = shape[:-3]

        x_reshaped = x.view(*batch_dims, C // 2, 2, *spatial_dims)
        real_part = x_reshaped[..., 0, :, :]  # [..., C//2, H, W]
        imag_part = x_reshaped[..., 1, :, :]  # [..., C//2, H, W]

        # Create complex tensor
        return torch.complex(real_part, imag_part)  # [..., C//2, H, W] complex

    # [AUDIT FIX] Strict mode to catch physics bugs
    if strict:
        raise ValueError(
            f"_to_complex(strict=True): Cannot convert pure real tensor {x.shape} "
            f"to complex. Expected complex input or real/imag encoded tensor "
            f"(shape [B, 2, H, W] or (..., 2)). This may indicate a physics bug "
            f"where complex k-space/image data was expected but real provided."
        )

    # [RELAXED CONSTRAINT] Allow real inputs by casting to complex (zero phase).
    # This prevents crashes in standard tests and non-physics-strict pipelines.
    logger.debug(
        f"_to_complex: Casting real tensor {x.shape} to complex with zero imaginary. "
        f"Use strict=True to catch potential physics bugs."
    )
    return x.to(dtype=_working_complex_dtype(x.dtype))


def _working_complex_dtype(dtype: torch.dtype) -> torch.dtype:
    """The complex dtype every FFT in this module runs in for an input of ``dtype``.

    float64 and complex128 keep double precision (complex128). Everything else,
    float32 / complex64 and also float16, bfloat16 and complex32, runs in complex64:
    torch has no half-precision FFT for arbitrary sizes and the lift is the NaN guard
    of mixed-precision training.
    """
    return torch.complex128 if dtype in (torch.float64, torch.complex128) else torch.complex64


def _as_working_complex(x: torch.Tensor) -> torch.Tensor:
    """:func:`_to_complex`, then the working dtype of :func:`_working_complex_dtype`."""
    z = _to_complex(x)
    return z.to(_working_complex_dtype(z.dtype))


def _to_ri(x: torch.Tensor) -> torch.Tensor:
    """Convert complex tensor to real-imag stacked at last dim."""
    if not torch.is_complex(x):
        return torch.stack((x, torch.zeros_like(x)), dim=-1)
    return torch.view_as_real(x)


def centred_freqs(
    n: int, device: torch.device | str | None = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Cycles-per-pixel of each sample on a ``fft2c`` axis of length ``n`` (DC at ``n // 2``).

    The grid that makes ``fft2c(x) * exp(-2j*pi*f*d)`` an exact shift by ``d`` pixels.
    ``linspace(-0.5, 0.5, n)`` is not this grid: its spacing is ``1/(n-1)`` and it has no
    zero at the DC sample.
    """
    return (torch.arange(n, device=device, dtype=dtype) - n // 2) / n


_EVEN_CENTRE_SIGNS: dict[
    tuple[tuple[int, ...], str, torch.dtype], tuple[torch.Tensor, torch.Tensor]
] = {}


def _centred_fftn_even(x: torch.Tensor, k: int, inverse: bool) -> torch.Tensor | None:
    """Centred FFT over the last ``k`` axes when every one of them is even, else ``None``.

    On an even axis the centring phases of ``ifftshift -> fft -> fftshift`` are
    exactly ``+-1``, so the rolls collapse into one real sign pattern before and
    one after a plain FFT. The roll copies were most of the cost.
    """
    shape = tuple(x.shape[-k:])
    if any(n % 2 for n in shape):
        return None
    real_dtype = torch.float64 if x.dtype == torch.complex128 else torch.float32
    key = (shape, str(x.device), real_dtype)
    signs = _EVEN_CENTRE_SIGNS.get(key)
    if signs is None:
        # Built on the input's device: a host-built pattern would cost a synchronising copy.
        # Outside inference mode: a cached inference tensor breaks every later autograd call.
        with torch.inference_mode(False):
            parity = torch.zeros(shape, dtype=torch.long, device=x.device)
            for axis, n in enumerate(shape):
                index = torch.arange(n, device=x.device)
                parity = parity + index.view(*(n if j == axis else 1 for j in range(k)))
            pre = (1 - 2 * (parity % 2)).to(real_dtype)
            const = (-1) ** sum(n // 2 for n in shape)
            signs = (pre, pre * const)
        _EVEN_CENTRE_SIGNS[key] = signs
    pre, post = signs
    dims = tuple(range(x.ndim - k, x.ndim))
    transform = torch.fft.ifftn if inverse else torch.fft.fftn
    return post * transform(x * pre, dim=dims, norm="ortho")


@dynamo_disable
def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Centered 2D FFT with orthonormal normalization.

    [STABILIZATION FIX 3.3] Wrapped in FP32 context to prevent NaN gradients
    during mixed-precision training.

    ``ifftshift`` moves the image centre (index ``N // 2``) to index 0, where
    ``fft2`` expects the origin; ``fftshift`` then moves DC back to ``N // 2``.
    Using the two in the opposite order is a no-op on EVEN lengths (there
    ``fftshift == ifftshift``) but mis-centres every ODD axis by one index.

    Args:
        x: complex tensor (..., H, W), image centre at index ``N // 2``

    Returns:
        complex tensor (..., H, W) k-space with DC at index ``N // 2``: complex128 for a
        complex128 / float64 input, complex64 for every other dtype (float16, bfloat16
        and inputs produced under autocast included), always computed with autocast off.
    """
    with autocast_off(x):
        x = _as_working_complex(x)
        if _host_fft_serves(x):
            src = x.detach().resolve_conj().contiguous()
            out = torch.empty_like(src)
            _native.fft2c_into(src.numpy(), out.numpy())
            return out
        fast = _centred_fftn_even(x, 2, inverse=False)
        if fast is not None:
            return fast
        x = torch.fft.ifftshift(x, dim=(-2, -1))
        k = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")
        k = torch.fft.fftshift(k, dim=(-2, -1))
        return k


@dynamo_disable
def ifft2c(k: torch.Tensor) -> torch.Tensor:
    """Centered 2D inverse FFT with orthonormal normalization.

    [STABILIZATION FIX 3.3] Wrapped in FP32 context to prevent NaN gradients
    during mixed-precision training.

    Args:
        k: complex tensor (..., H, W) k-space with DC at index ``N // 2``

    Returns:
        complex tensor (..., H, W), image centre at index ``N // 2``; dtype as in
        :func:`fft2c` (complex128 for double input, complex64 otherwise).
    """
    with autocast_off(k):
        k = _as_working_complex(k)
        if _host_fft_serves(k):
            return torch.from_numpy(_native.ifft2c(k.detach().resolve_conj().contiguous().numpy()))
        fast = _centred_fftn_even(k, 2, inverse=True)
        if fast is not None:
            return fast
        k = torch.fft.ifftshift(k, dim=(-2, -1))
        x = torch.fft.ifft2(k, dim=(-2, -1), norm="ortho")
        x = torch.fft.fftshift(x, dim=(-2, -1))
        return x


def fft1c(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Centered 1-D FFT along ``dim`` with orthonormal normalization.

    The single-axis counterpart of :func:`fft2c`, for operators that work in
    hybrid space (one axis in k-space, the other in the image domain): the
    readout-axis transform of ``MultiCoilForwardOperator`` used to spell the
    three shift/transform calls inline (non-negotiable 2). ``ifftshift`` moves
    the centre of ``dim`` to index 0, the transform runs along ``dim`` alone,
    and ``fftshift`` returns DC to ``N // 2``. FP32 like the 2-D helpers.

    Args:
        x: complex (or real / real-imag) tensor; centre of ``dim`` at ``N // 2``
        dim: the axis to transform

    Returns:
        complex tensor (dtype as in :func:`fft2c`) with DC of ``dim`` at index ``N // 2``
    """
    with autocast_off(x):
        x = _as_working_complex(x)
        x = torch.fft.ifftshift(x, dim=dim)
        k = torch.fft.fft(x, dim=dim, norm="ortho")
        return torch.fft.fftshift(k, dim=dim)


def ifft1c(k: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Centered 1-D inverse FFT along ``dim`` with orthonormal normalization (see :func:`fft1c`)."""
    with autocast_off(k):
        k = _as_working_complex(k)
        k = torch.fft.ifftshift(k, dim=dim)
        x = torch.fft.ifft(k, dim=dim, norm="ortho")
        return torch.fft.fftshift(x, dim=dim)


def fft1_uncentered(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Uncentered 1-D FFT along ``dim`` (DC at index 0), orthonormal, FP32.

    For data whose convention keeps DC at index 0 (``centered=False`` on the
    forward operator); the centered helpers above are the default.
    """
    with autocast_off(x):
        return torch.fft.fft(_as_working_complex(x), dim=dim, norm="ortho")


def ifft1_uncentered(k: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Uncentered 1-D inverse FFT along ``dim`` (see :func:`fft1_uncentered`)."""
    with autocast_off(k):
        return torch.fft.ifft(_as_working_complex(k), dim=dim, norm="ortho")


def fft2_uncentered_last2(x: torch.Tensor) -> torch.Tensor:
    """Uncentered 2-D FFT over the trailing two axes of any rank (DC at index 0), orthonormal, FP32.

    Distinct from :func:`fft_volume_spatial_uncentered`, which takes a 5-D
    ``(B, C, D, H, W)`` volume and whose inverse returns the real part: this pair
    keeps the rank and the complex values, which is what the forward operator's
    ``centered=False`` branch needs on ``(B, coils, H, W)`` k-space.
    """
    with autocast_off(x):
        return torch.fft.fft2(_as_working_complex(x), dim=(-2, -1), norm="ortho")


def ifft2_uncentered_last2(k: torch.Tensor) -> torch.Tensor:
    """Uncentered 2-D inverse FFT over the trailing two axes, complex out (see :func:`fft2_uncentered_last2`)."""
    with autocast_off(k):
        return torch.fft.ifft2(_as_working_complex(k), dim=(-2, -1), norm="ortho")


def fft2c_masked(x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Centered 2D FFT with optional sampling mask.

    Args:
        x: complex tensor (..., H, W)
        mask: real sampling mask broadcastable to k-space (..., H, W)

    Returns:
        complex tensor (..., H, W)

    """
    kspace = fft2c(x)

    if mask is not None:
        # Ensure mask is real and broadcastable
        if torch.is_complex(mask):
            mask = mask.real
        kspace = kspace * mask

    return kspace


def ifft2c_masked(k: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Centered 2D inverse FFT with optional sampling mask.

    Args:
        k: complex tensor (..., H, W)
        mask: real sampling mask broadcastable to k-space (..., H, W)

    Returns:
        complex tensor (..., H, W)

    """
    # Apply mask before inverse FFT if provided
    if mask is not None:
        if torch.is_complex(mask):
            mask = mask.real
        k = k * mask

    return ifft2c(k)


def spatial_dims(x: torch.Tensor) -> tuple[int, ...]:
    """Spatial axes of a ``[B, C, *spatial]`` tensor (2-D or 3-D).

    The spatial axes are the trailing ones in tensor order; canonical volumes
    are ``(B, C, D, H, W)``.

    Args:
        x: Tensor shaped ``[B, C, H, W]`` or ``[B, C, D, H, W]``.

    Returns:
        The trailing axis indices, i.e. ``(2, 3)`` or ``(2, 3, 4)``.

    Raises:
        ValueError: If the tensor is neither 2-D nor 3-D spatially. No silent
            fallback to a guessed rank (non-negotiable 3).
    """
    ndim = x.ndim - 2
    if ndim not in (2, 3):
        raise ValueError(f"expected [B, C, H, W] or [B, C, D, H, W], got shape {tuple(x.shape)}")
    return tuple(range(2, x.ndim))


def _resolve_dims(x: torch.Tensor, dims: tuple[int, ...] | None) -> tuple[int, ...]:
    """Normalise an explicit ``dims`` override, or fall back to every spatial axis."""
    if dims is None:
        return spatial_dims(x)
    return tuple(a % x.ndim for a in dims)


@dynamo_disable
def fftnc(x: torch.Tensor, dims: tuple[int, ...] | None = None) -> torch.Tensor:
    """CENTRED N-D FFT over the spatial axes, each channel independently.

    The N-D companion to :func:`fft2c`: ``ifftshift -> fftn(norm="ortho") ->
    fftshift``, so DC lands at the geometric centre and the transform is
    unitary. Works on 2-D and 3-D spatial ranks alike.

    Unlike :func:`fft2c` this does **not** call :func:`_to_complex`, and that is
    the whole reason both exist. ``_to_complex`` reinterprets a *real* tensor
    with an even channel count as interleaved real/imag pairs, so it changes the
    channel count: a real 8-frame magnitude stack silently collapses to 4
    complex images, and ``[B, 2, H, W]`` comes back as ``[B, 1, H, W]``.

    Choose :func:`fft2c` when the tensor really is real-interleaved complex MRI
    k-space and the caller wants that reinterpretation. Choose this when the
    channel axis must survive the transform -- including when *correcting an
    existing uncentered call*, where swapping in ``fft2c`` would smuggle a
    channel-layout change into what should be a centering-only fix.

    Args:
        x: Tensor shaped ``[B, C, H, W]`` or ``[B, C, D, H, W]``.
        dims: Axes to transform. Defaults to every spatial axis. Pass an
            explicit tuple (e.g. ``(-2, -1)``) for an in-plane transform of a
            volume, where the default would give a 3-D transform instead.

    Returns:
        Complex centred spectrum of the same shape.
    """
    d = _resolve_dims(x, dims)
    with autocast_off(x):
        xc = x.to(_working_complex_dtype(x.dtype))
        if d == tuple(range(x.ndim - len(d), x.ndim)):
            fast = _centred_fftn_even(xc, len(d), inverse=False)
            if fast is not None:
                return fast
        z = torch.fft.ifftshift(xc, dim=d)
        k = torch.fft.fftn(z, dim=d, norm="ortho")
        return torch.fft.fftshift(k, dim=d)


@dynamo_disable
def ifftnc(k: torch.Tensor, dims: tuple[int, ...] | None = None) -> torch.Tensor:
    """Inverse of :func:`fftnc` -- CENTRED N-D inverse FFT.

    Args:
        k: Centred spectrum shaped ``[B, C, H, W]`` or ``[B, C, D, H, W]``.
        dims: Axes to transform; must match the forward call. Defaults to every
            spatial axis.

    Returns:
        Complex image of the same shape.
    """
    d = _resolve_dims(k, dims)
    with autocast_off(k):
        kc = k.to(_working_complex_dtype(k.dtype))
        if d == tuple(range(k.ndim - len(d), k.ndim)):
            fast = _centred_fftn_even(kc, len(d), inverse=True)
            if fast is not None:
                return fast
        z = torch.fft.ifftshift(kc, dim=d)
        x = torch.fft.ifftn(z, dim=d, norm="ortho")
        return torch.fft.fftshift(x, dim=d)


def coil_combine_rss(img_coils: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Root-sum-of-squares coil combination in image domain.

    Args:
        img_coils: complex image tensor (B, C_coils, H, W)

    Returns:
        real magnitude image (B, 1, H, W)

    """
    img_coils = _to_complex(img_coils)
    mag2 = (img_coils.real**2 + img_coils.imag**2).sum(dim=1, keepdim=True)
    return torch.sqrt(mag2 + eps)


def apply_mask(kspace: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Apply a sampling mask to k-space if provided.

    mask should be broadcastable to kspace (B, 1 or C, H, W) and real-valued in
    {0,1}.
    """
    if mask is None:
        return kspace
    # Ensure mask is real and broadcastable
    if torch.is_complex(mask):
        mask = mask.real
    return kspace * mask


def sense_forward(
    img: torch.Tensor,
    smaps: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward operator A: image -> k-space.

    Args:
        img: real image (B, 1 or C, H, W)
        smaps: complex sensitivity maps (B, C_coils, H, W) or None for
            single-coil
        mask: real sampling mask broadcastable to k-space; ``None`` means fully
            sampled and equals an all-ones mask
    Returns:
        kspace: complex k-space (B, C_coils or C, H, W)

    Raises:
        ValueError: the image and maps differ in rank, or the image has neither 1
            channel nor one per coil.
    """
    img_c = _to_complex(img)
    if smaps is None:
        return apply_mask(fft2c(img_c), mask)
    smaps_c = _to_complex(smaps)
    # One image per coil or one image for every coil, on the same axis layout; any
    # other shape would broadcast silently into a k-space no coil acquired.
    if img_c.dim() != smaps_c.dim() or img_c.shape[1] not in (1, smaps_c.shape[1]):
        raise ValueError(
            f"sense_forward: image {tuple(img_c.shape)} against coil maps "
            f"{tuple(smaps_c.shape)}: expected the same rank and 1 image channel or one "
            f"per coil (got {img_c.shape[1]} channels for {smaps_c.shape[1]} coils)."
        )
    kspace = fft2c(img_c * smaps_c)
    return apply_mask(kspace, mask)


def sense_adjoint(
    kspace: torch.Tensor,
    smaps: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    combine_rss: bool = False,
    normalize: bool = False,
    min_support_frac: float = 1e-2,
) -> torch.Tensor:
    """Adjoint operator A^H: k-space -> image.

    Args:
        kspace: complex k-space (B, C_coils or C, H, W)
        smaps: complex sensitivity maps (B, C_coils, H, W) or None
        mask: optional sampling mask; ``None`` means fully sampled
        combine_rss: if True and smaps provided, return RSS magnitude;
            else SENSE combine
        normalize: divide by ``sum_c |S_c|^2``, turning the matched-filter
            adjoint ``(sum_c|S_c|^2) * m`` into an estimate of ``m`` itself.
            Default ``False`` keeps A^H, which is what a physics expression
            means by "adjoint"; ``True`` is what a *readout* or an image-domain
            fidelity term wants, because the shading is otherwise a spatial
            weight nobody chose. Delegates to ``coil_combine_sense``, the
            measured owner of that divide and of its support floor
            (non-negotiable 17) -- do not re-derive the denominator here.
        min_support_frac: forwarded to ``coil_combine_sense``; inert unless
            ``normalize``.
    Returns:
        complex image (B, 1 or C, H, W) if smaps provided; else complex image
        matching input channels

    """
    kspace = apply_mask(_to_complex(kspace), mask)
    img = ifft2c(kspace)
    if smaps is not None:
        smaps_c = _to_complex(smaps)
        if combine_rss:
            return coil_combine_rss(img)
        if normalize:
            return coil_combine_sense(img, smaps_c, min_support_frac=min_support_frac)
        # SENSE combine: sum over coils of conj(smaps) * img_coil
        if coil_native.takes_adjoint(img, smaps_c):
            return coil_native.sense_adjoint(img, smaps_c)
        img = (img * torch.conj(smaps_c)).sum(dim=1, keepdim=True)
    return img


def normal_weight(mask: torch.Tensor | None) -> torch.Tensor | None:
    r"""The k-space weight of :math:`A^HA`, :math:`M^2`, moved to the uncentred FFT layout.

    ``sense_forward`` and ``sense_adjoint`` each apply ``Re(mask)``, so the normal
    operator weights k-space by its square. Compute it once per operator.
    """
    if mask is None:
        return None
    m = mask.real if torch.is_complex(mask) else mask
    return torch.fft.ifftshift(m * m, dim=(-2, -1))


def sense_normal(
    img: torch.Tensor, smaps: torch.Tensor | None, weight: torch.Tensor | None
) -> torch.Tensor:
    r""":math:`A^H A x=\sum_c\bar S_c\,F^{-1}WF(S_cx)` with no centring shifts.

    Equal to ``sense_adjoint(sense_forward(x, S, M), S, M)``: :math:`F^{-1}WF` is a
    circular convolution, which commutes with the ``fftshift``/``ifftshift`` pairs
    ``fft2c``/``ifft2c`` wrap around the FFT (odd sizes included), so they cancel once
    the weight is shifted (:func:`normal_weight`). ``img`` is a ``[B, 1, H, W]`` complex
    image; the per-coil-image mode of ``sense_forward`` is not covered.
    """
    if not torch.is_complex(img) or img.dim() != 4 or img.shape[1] != 1:
        raise ValueError(f"sense_normal needs a complex [B, 1, H, W] image, got {tuple(img.shape)} {img.dtype}.")
    with autocast_off(img):
        coils = img if smaps is None else img * _to_complex(smaps)
        if weight is None:
            out = coils.to(_working_complex_dtype(coils.dtype))
        else:
            k = torch.fft.fft2(coils.to(_working_complex_dtype(coils.dtype)), dim=(-2, -1), norm="ortho") * weight
            out = torch.fft.ifft2(k, dim=(-2, -1), norm="ortho")
        if smaps is None:
            return out
        return (out * torch.conj(_to_complex(smaps))).sum(dim=1, keepdim=True)


def coil_combine(
    coil_imgs: torch.Tensor, method: str = "rss", smaps: torch.Tensor | None = None
) -> torch.Tensor:
    """Combine coil images ``(B, C, H, W)`` -> ``(B, 1, H, W)`` real magnitude.

    Raises on unknown method or sense-without-smaps (no silent fallback)."""
    if method == "rss":
        return coil_combine_rss(coil_imgs)
    if method == "sense":
        if smaps is None:
            raise ValueError("coil_combine method='sense' requires smaps")
        # Roemer: the divide is what distinguishes the *combine* (an unbiased
        # magnetization estimate) from the matched-filter *adjoint*, which
        # correctly omits it. ``coil_combine_sense`` owns that divide and the
        # relative support floor it needs -- an additive Tikhonov term in its
        # place measures 1.7e-2 relative error against the clamp's 6.7e-8.
        return coil_combine_sense(_to_complex(coil_imgs), _to_complex(smaps)).abs()
    raise ValueError(f"Unknown coil combine method {method!r}. Valid: rss, sense.")


def fft_volume_slice_dimension_uncentered(volume: torch.Tensor) -> torch.Tensor:
    """Apply FFT along slice dimension (z-axis).

    Args:
        volume: (B, C, D, H, W) or (D, H, W)

    Returns:
        (B, C, D, H, W) or (D, H, W) in Fourier domain
    """
    # Ensure 3D
    if volume.ndim == 3:
        volume = volume.unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
    elif volume.ndim == 4:
        volume = volume.unsqueeze(1)  # (B, 1, D, H, W)

    # Apply batched FFT along depth dimension (dim=2)
    kspace = torch.fft.fft(volume, dim=2, norm="ortho")
    return kspace


def ifft_volume_slice_dimension_uncentered(
    kspace: torch.Tensor, return_complex: bool = False
) -> torch.Tensor:
    """Inverse FFT along slice dimension.

    Args:
        kspace: (B, C, D, H, W) or (D, H, W)
        return_complex: If True, returns the full complex tensor.
            Default False preserves legacy behavior (returns ``.real``)
            but discards phase. Phase-aware reconstruction MUST pass
            ``return_complex=True``. See findings booklet 2026-05-05 P-1.

    Returns:
        Real part of inverse FFT (default) or complex tensor.
    """
    image = torch.fft.ifft(kspace, dim=2, norm="ortho")
    return image if return_complex else image.real


def fft_volume_spatial_uncentered(volume: torch.Tensor) -> torch.Tensor:
    """Apply FFT along spatial dimensions (H, W).

    Args:
        volume: (B, C, D, H, W)

    Returns:
        (B, C, D, H, W) in Fourier domain
    """
    # Reshape for batched FFT: combine batch + channel + depth
    original_shape = volume.shape
    B, C, D, H, W = original_shape

    # Flatten spatial batch dimension
    volume_flat = volume.contiguous().view(B * C * D, H, W)

    # Apply 2D FFT (batched across first dimension)
    kspace_flat = torch.fft.fft2(volume_flat, norm="ortho")

    # Reshape back
    kspace = kspace_flat.contiguous().view(original_shape)
    return kspace


def ifft_volume_spatial_uncentered(
    kspace: torch.Tensor, return_complex: bool = False
) -> torch.Tensor:
    """Inverse FFT along spatial dimensions (H, W).

    Args:
        kspace: (B, C, D, H, W)
        return_complex: If True, returns the full complex tensor.
            Default False preserves legacy behavior (returns ``.real``)
            but discards phase. See findings booklet 2026-05-05 P-1.

    Returns:
        Real part of inverse FFT (default) or complex tensor.
    """
    original_shape = kspace.shape
    B, C, D, H, W = original_shape

    kspace_flat = kspace.contiguous().view(B * C * D, H, W)
    image_flat = torch.fft.ifft2(kspace_flat, norm="ortho")
    image = image_flat.contiguous().view(original_shape)
    return image if return_complex else image.real


def fft_volume_full3d_uncentered(volume: torch.Tensor) -> torch.Tensor:
    """Apply 3D FFT (most efficient for isotropic volumes).

    Args:
        volume: (B, C, D, H, W)

    Returns:
        (B, C, D, H, W) in Fourier domain
    """
    kspace = torch.fft.fftn(volume, dim=(2, 3, 4), norm="ortho")
    return kspace


def ifft_volume_full3d_uncentered(
    kspace: torch.Tensor, return_complex: bool = False
) -> torch.Tensor:
    """Inverse 3D FFT.

    Args:
        kspace: (B, C, D, H, W)
        return_complex: If True, returns the full complex tensor.
            Default False preserves legacy behavior (returns ``.real``)
            but discards phase. Phase-aware reconstruction MUST pass
            ``return_complex=True``. See findings booklet 2026-05-05 P-1.

    Returns:
        Real part of inverse FFT (default) or complex tensor.
    """
    image = torch.fft.ifftn(kspace, dim=(2, 3, 4), norm="ortho")
    return image if return_complex else image.real


def get_fft_ops() -> dict[str, Callable]:
    """Get dictionary of FFT operation functions.

    Returns:
        dict mapping operation names to callable functions

    """
    return {
        "fft2c": fft2c,
        "ifft2c": ifft2c,
        "fft2c_masked": fft2c_masked,
        "ifft2c_masked": ifft2c_masked,
        "fftnc": fftnc,
        "ifftnc": ifftnc,
        "fft1c": fft1c,
        "ifft1c": ifft1c,
        "fft1_uncentered": fft1_uncentered,
        "ifft1_uncentered": ifft1_uncentered,
        "fft2_uncentered_last2": fft2_uncentered_last2,
        "ifft2_uncentered_last2": ifft2_uncentered_last2,
        "sense_forward": sense_forward,
        "sense_adjoint": sense_adjoint,
        "coil_combine_rss": coil_combine_rss,
        "apply_mask": apply_mask,
        "fft_volume_slice_dimension_uncentered": fft_volume_slice_dimension_uncentered,
        "ifft_volume_slice_dimension_uncentered": ifft_volume_slice_dimension_uncentered,
        "fft_volume_spatial_uncentered": fft_volume_spatial_uncentered,
        "ifft_volume_spatial_uncentered": ifft_volume_spatial_uncentered,
        "fft_volume_full3d_uncentered": fft_volume_full3d_uncentered,
        "ifft_volume_full3d_uncentered": ifft_volume_full3d_uncentered,
    }


__all__ = [
    "_to_complex",
    "_to_ri",
    "apply_mask",
    "centred_freqs",
    "coil_combine",
    "coil_combine_rss",
    "fft1_uncentered",
    "fft1c",
    "fft2c",
    "fft2c_masked",
    "fft_volume_full3d_uncentered",
    "fft_volume_slice_dimension_uncentered",
    "fft_volume_spatial_uncentered",
    "fftnc",
    "get_fft_ops",
    "ifft1_uncentered",
    "ifft1c",
    "fft2_uncentered_last2",
    "ifft2_uncentered_last2",
    "ifft2c",
    "ifft2c_masked",
    "ifft_volume_full3d_uncentered",
    "ifft_volume_slice_dimension_uncentered",
    "ifft_volume_spatial_uncentered",
    "ifftnc",
    "normal_weight",
    "sense_adjoint",
    "sense_forward",
    "sense_normal",
    "spatial_dims",
]
