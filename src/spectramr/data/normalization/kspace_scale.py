"""How a k-space scale is measured: the image-domain and robust scales, the ACS band and window,
and the scale domains and references a spec may name."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from spectramr.core import native_extension
from spectramr.core.quantile import robust_quantile
from spectramr.data.normalization.image_math import (
    compute_magnitude,
)
from spectramr.infrastructure.physics import coil_native

if TYPE_CHECKING:
    from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec

_op = native_extension.op("data.normalization runs the norm:kspace_* ops through the extension")


def kspace_image_domain_scale(
    data: torch.Tensor,
    *,
    percentile: float = 0.95,
    channel_dim: int = 0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Parseval-compliant robust scale: a percentile of the IMAGE-domain RSS.

    The alternative to scaling by a k-space magnitude percentile. k-space is
    heavy-tailed at DC, so a k-space quantile says little about the brightness
    of the reconstructed image; taking the quantile *after* ``ifft2c`` + coil
    RSS instead puts the reconstructed **image** at ~unit scale, which is what
    image-domain losses and metrics are graded in.

    This is the scale ``M4RawRepetitionDataset`` used to compute inline. It
    lives here so the morphing stays in the transform layer (canonical home)
    and the dataset can go back to matching and serving.

    The spatial plane is the two axes **immediately following** *channel_dim*,
    which is what every layout in this codebase uses: TorchIO ``(C, H, W, D)``
    and bare ``(C, H, W)`` with ``channel_dim=0``, batched ``(B, C, H, W)`` with
    ``channel_dim=1``. Taking the trailing two axes instead would transform over
    ``(W, D)`` for a multi-slice TorchIO subject — a ~2.6x wrong scale on
    structured anatomy (and, note, an error invisible to white-noise fixtures,
    which are invariant under any unitary transform).

    Args:
        data: Complex or real-stacked interleaved k-space, with real/imag
            interleaved along *channel_dim* when real.
        percentile: Quantile in ``(0, 1]`` of the image-domain RSS magnitude.
        channel_dim: Channel/coil axis. Spatial axes are the next two.
        eps: Numerical-stability floor.

    Returns:
        Scalar scale tensor, clamped to ``>= eps``.
    """
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    cd = channel_dim % data.ndim
    if torch.is_complex(data):
        complex_k = data
    else:
        n = data.shape[cd]
        if n % 2 != 0:
            # A real k-space tensor is declared Re/Im interleaved; an odd width is not that,
            # and a k-space-magnitude quantile in its place would be a scale in other units.
            raise ValueError(
                f"[kspace_image_domain_scale] a real k-space tensor must be Re/Im interleaved "
                f"along channel_dim={channel_dim}, and this one has {n} channels. Serve it "
                "complex or interleaved, or declare data.processing.kspace_scale_domain: kspace."
            )
        idx = torch.arange(n, device=data.device)
        real = data.index_select(cd, idx[0::2])
        imag = data.index_select(cd, idx[1::2])
        complex_k = torch.complex(real.float(), imag.float())

    if complex_k.ndim < cd + 3:
        raise ValueError(
            f"[kspace_image_domain_scale] channel_dim={channel_dim} needs two "
            f"spatial axes after it, but the tensor is {tuple(complex_k.shape)}."
        )

    # Coil -> axis 0, spatial (H, W) -> the last two, so ifft2c sees the
    # [N, H, W] layout it centres/orthonormalises per slice.
    moved = torch.movedim(complex_k, (cd, cd + 1, cd + 2), (0, -2, -1))
    h, w = moved.shape[-2], moved.shape[-1]
    images = ifft2c(moved.reshape(-1, h, w)).reshape(moved.shape)

    # Coil RSS along the (now leading) coil axis.
    if moved.shape[0] > 1:
        rss = torch.sqrt((images.abs() ** 2).sum(dim=0) + eps)
    elif coil_native.reduces(images):
        rss = coil_native.magnitude(images)[0]
    else:
        rss = images.abs()

    return robust_quantile(rss.flatten().float(), percentile).clamp(min=eps)


def acs_band_rows(height: int, fraction: float, *, min_lines: int = 1) -> slice:
    """The centred calibration band of ``fraction`` of ``height`` phase-encode lines.

    The single owner of the ACS band: the ``acs`` scale domain reads it and
    ``complementary_rep_masking`` places it in every mask, so the scale is
    invariant to the mask only while both use this width. The width rounds, as
    the masks always have; ``min_lines=0`` lets ``fraction=0`` mean no band.
    Centred on the DC row ``height // 2`` that ``fft2c`` places;
    ``(height - n) // 2`` sits one row off it for odd ``n``.
    """
    n = max(min_lines, round(height * fraction))
    start = height // 2 - n // 2
    return slice(start, start + n)


def _kspace_patch_scale(
    spec: KSpaceNormalizationSpec, kspace: torch.Tensor, cd: int
) -> torch.Tensor:
    magnitude = compute_magnitude(kspace, eps=spec.eps)
    sample = magnitude
    # Centre patch: the spatial plane sits right after the channel axis,
    # matching kspace_image_domain_scale rather than assuming trailing dims.
    if spec.log_scaling and spec.center_fraction is not None and magnitude.ndim >= cd + 3:
        sh, sw = magnitude.shape[cd + 1], magnitude.shape[cd + 2]
        ch = max(1, int(sh * spec.center_fraction))
        cw = max(1, int(sw * spec.center_fraction))
        sample = magnitude.narrow(cd + 1, (sh - ch) // 2, ch).narrow(cd + 2, (sw - cw) // 2, cw)
    scale = robust_quantile(sample.flatten().float(), spec.percentile)
    return torch.clamp(scale, min=spec.eps)


def _image_scale(spec: KSpaceNormalizationSpec, kspace: torch.Tensor, cd: int) -> torch.Tensor:
    return kspace_image_domain_scale(
        kspace, percentile=spec.percentile, channel_dim=cd, eps=spec.eps
    )


def _acs_scale(spec: KSpaceNormalizationSpec, kspace: torch.Tensor, cd: int) -> torch.Tensor:
    # Only the band every rung acquires contributes, so the fully sampled
    # reference and any undersampled measurement of it give the same scale.
    # The band runs along the phase-encode axis: plane dim -2 is ``cd + 1``,
    # dim -1 is ``cd + 2`` (#2160; it was always ``cd + 1``).
    index: list[slice] = [slice(None)] * kspace.ndim
    assert spec.center_fraction is not None, "KSpaceNormalizationSpec rejects acs without it"
    dim = cd + (1 if spec.phase_encode_axis == -2 else 2)
    index[dim] = acs_band_rows(kspace.shape[dim], spec.center_fraction)
    band = torch.zeros_like(kspace)
    band[tuple(index)] = kspace[tuple(index)]
    return _image_scale(spec, band, cd)


def acs_window(height: int, width: int, fraction: float) -> tuple[slice, slice]:
    """``(rows, cols)`` of the centred ``n x n`` calibration window, ``n = round(fraction * width)``.

    The single owner of the 2-D ACS window: every 2-D repetition mask contains it
    (``rep_mask_patterns.calibration_region``) and the ``acs_window`` scale domain
    reads it, so that scale is the same on the reference and on any 2-D mask.
    """
    n = round(width * fraction)
    r0, c0 = height // 2 - n // 2, width // 2 - n // 2
    return slice(max(0, r0), r0 + n), slice(max(0, c0), c0 + n)


def _acs_window_scale(spec: KSpaceNormalizationSpec, kspace: torch.Tensor, cd: int) -> torch.Tensor:
    # The ``acs`` band is whole phase-encode lines, which a Poisson-disc or radial
    # mask does not keep; the square window inside every 2-D mask is what it keeps.
    assert spec.center_fraction is not None, "KSpaceNormalizationSpec rejects acs_window without it"
    rows, cols = acs_window(kspace.shape[cd + 1], kspace.shape[cd + 2], spec.center_fraction)
    index: list[slice] = [slice(None)] * kspace.ndim
    index[cd + 1], index[cd + 2] = rows, cols
    window = torch.zeros_like(kspace)
    window[tuple(index)] = kspace[tuple(index)]
    return _image_scale(spec, window, cd)


_SCALE_DOMAIN_FNS = {
    "kspace": _kspace_patch_scale,
    "image": _image_scale,
    "acs": _acs_scale,
    "acs_window": _acs_window_scale,
}

#: The advertised set of scale domains. An unknown value raises rather than
#: degrading to a default (pitfall #9).
KSPACE_SCALE_DOMAINS = tuple(_SCALE_DOMAIN_FNS)

#: Which k-space image of a subject the scale is measured on
#: (``data.processing.kspace_scale_reference``). ``"target"`` is the historical
#: order, ``kspace`` then ``target`` then ``input``; ``"input"`` is what a
#: deployed model sees, since prediction has no target. Advertised set.
KSPACE_SCALE_REFERENCES = ("target", "input")

#: The historical reference order behind ``scale_reference="target"``.
_TARGET_FIRST_ORDER = ("kspace", "target", "input")

#: Scale domains whose value a mask that keeps the calibration band in full does not
#: change, so the scale measured on an undersampled input equals the one measured on
#: the fully sampled target. Only ``acs``: the band is whole phase-encode lines, which
#: every rung acquires. Checked numerically in ``test_normalization_ssot.py``.
MASK_INVARIANT_SCALE_DOMAINS = ("acs",)

#: Second-contrast images. They take their own scale and never supply the reference.
_SOURCE_KSPACE_KEYS = frozenset({"kspace_source"})
