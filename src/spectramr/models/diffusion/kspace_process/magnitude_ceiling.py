"""Magnitude ceilings that bound a written k-space coefficient."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from spectramr.data.normalization.kspace_log import (
    compress_magnitude_log,
    decompress_magnitude_log,
)
from spectramr.infrastructure.physics.data_consistency import VALID_DC_METHODS
from spectramr.models.diffusion.kspace_process.paired import (
    paired_magnitude,
    paired_squared_magnitude,
)

if TYPE_CHECKING:
    from torch import Tensor


#: How a predicted coefficient's magnitude ceiling is referenced.
#:   global_max — ``ratio * max|measured|`` over the whole tensor (legacy).
#:   band_local — ``ratio * max|measured|`` within the coefficient's own radial
#:                frequency band, with a monotone non-increasing envelope filling
#:                bands the measurement never sampled.
VALID_CLIP_REFERENCES: frozenset[str] = frozenset({"global_max", "band_local"})

#: The one owner of the default every reader falls back to when the YAML names none.
DEFAULT_CLIP_REFERENCE = "band_local"

#: The one owner of the reverse-loop magnitude-ceiling ratio when the YAML names none.
DEFAULT_REVERSE_CLIP_RATIO = 4.0


def clamp_to_magnitude_ceiling(x: Tensor, ceiling: Tensor, eps: float = 1e-8) -> Tensor:
    """Genuinely phase-preserving magnitude clamp (radial, not box).

    Scales each complex coefficient by ONE shared factor derived from its true
    modulus, so the constraint region is the disc ``|z| <= ceiling`` and the
    argument of ``z`` is exactly invariant.

    The elementwise predecessor — ``x * (ceil / x.abs()).clamp(max=1)`` — bounds
    ``|Re|`` and ``|Im|`` INDEPENDENTLY. That is a square of half-width
    ``ceiling``, whose corner sits at ``sqrt(2) * ceiling``, and because the two
    components are scaled by different factors it MOVES the phase (measured:
    5.71 deg -> 26.57 deg). Both effects are corrected here.

    Args:
        x: ``[..., C, H, W]``, complex or interleaved real-stacked.
        ceiling: broadcastable against the modulus. Both production ceilings are
            channel-broadcast (``[B, 1, H, W]`` from
            :func:`band_local_magnitude_ceiling`, ``[B, 1, 1, 1]`` from
            ``_magnitude_ceiling``'s ``global_max`` branch), so no new ceiling
            shape is required by this change. A ``+inf`` entry means unbounded:
            that coefficient passes through with scale 1 and no gradient from the
            clamp, which is how :func:`measured_write_ceiling` exempts hard-DC bins.
        eps: modulus floor, guarding 0/0 on unwritten coefficients.

    Returns:
        Same shape and dtype as ``x``.
    """
    # Floor the SQUARED modulus, then take the root. Flooring the modulus after
    # `sqrt` guards the forward divide but not the backward: at an exact zero
    # (hard DC copies the readout window's zeros into the output) `clamp_min`
    # returns 0 into sqrt's infinite gradient, 0 * inf = NaN, and every weight
    # goes NaN at the first optimizer step.
    modulus = torch.sqrt(paired_squared_magnitude(x).clamp_min(eps * eps))
    # An infinite ceiling must never reach the divide: its backward is 0 * inf = NaN
    # even where the clamp does not bind, so it is swapped out before and after.
    bounded = ~torch.isposinf(ceiling)
    ratio = torch.where(bounded, ceiling, torch.ones_like(ceiling)) / modulus
    scale = torch.where(bounded, ratio.clamp(max=1.0), torch.ones_like(ratio))
    if torch.is_complex(x):
        return x * scale
    # One scale per (Re, Im) pair -> expand back over the interleaved axis so
    # both components of a coefficient move together (this is what preserves
    # the phase).
    return x * scale.repeat_interleave(2, dim=-3)


#: DC writers whose measured bins stay within noise of ``y``; the clamp leaves those bins alone.
MEASUREMENT_PINNING_DC_METHODS = frozenset({"hard", "whitened_guard"})


#: The writer of the measured bins in an ``unconstrained`` control: the raw estimate.
UNCONSTRAINED_WRITER = "unconstrained"


def measured_bin_bound(writer: str) -> str:
    """``unbounded`` where ``writer`` pins the measured bins, ``max_ceil_measured`` where it
    blends; an unknown writer raises rather than being bounded as a blend."""
    if writer not in VALID_DC_METHODS and writer != UNCONSTRAINED_WRITER:
        raise ValueError(
            f"no measured-bin ceiling is declared for DC writer {writer!r}; known: "
            f"{sorted(VALID_DC_METHODS | {UNCONSTRAINED_WRITER})}."
        )
    return "unbounded" if writer in MEASUREMENT_PINNING_DC_METHODS else "max_ceil_measured"


def measured_write_ceiling(
    ceil: Tensor, measurement: Tensor, measured: Tensor, dc_method: str
) -> Tensor:
    """The ceiling a clamp applied after data consistency may enforce, per coefficient.

    ``ceil`` off the measured support. On it, no bound where the writer pins the bin to the
    measurement: ``hard`` writes ``y`` and ``whitened_guard`` writes ``y + delta`` with
    ``|delta| <= 3 sigma``, so no clamp rewrites an acquired coefficient. Any blend keeps
    ``max(ceil, |y|)``, since an unclamped blend carries the model's overshoot into the next
    input. ``band_local``'s running-minimum envelope sits below an outer band's measured
    maximum, and a whole-plane clamp cut those bins (#2310).

    Args:
        ceil: the magnitude ceiling, broadcastable against the modulus.
        measurement: ``[B, 2C, H, W]`` interleaved (or complex) measured k-space.
        measured: boolean support, broadcastable against the modulus (``[B, 1, H, W]``).
        dc_method: the ``dc_method`` that wrote the measured bins before the clamp.
    """
    magnitude = paired_magnitude(measurement)
    own = (
        torch.full_like(magnitude, float("inf"))
        if measured_bin_bound(dc_method) == "unbounded"
        else torch.maximum(ceil, magnitude)
    )
    return torch.where(measured, own, ceil)


def apply_ceiling_ratio(reference: Tensor, ratio: float, log_scaled: bool) -> Tensor:
    """Apply a magnitude ``ratio`` to a reference IN PHYSICAL UNITS.

    ``reverse_clip_ratio: 1.3`` is a statement about physical k-space magnitude:
    "no written coefficient may exceed 1.3x its reference". When
    ``data.processing.enable_log_scaling`` is on, the sampler runs on
    ``log1p(|k| / scale)``, and multiplying a COMPRESSED value by 1.3 is not a
    1.3x physical bound — it is ``expm1(1.3 * u) / expm1(u)``, which grows
    exponentially in the dynamic range ``u``. Measured on this arm's real M4Raw
    data (``u_max = 4.03``): a declared 1.3 realised **29.8x** (issue #1281).

    The correct compressed-domain ceiling is the compression of the physical
    ceiling, which is what this returns::

        physical:   ceil = ratio * ref
        log1p:      ceil = log1p(ratio * expm1(ref))

    Args:
        reference: reference magnitude, in whatever domain the sampler holds.
        ratio: the declared physical multiplier.
        log_scaled: whether ``reference`` is ``log1p``-compressed. Required —
            it cannot be inferred from the data, and defaulting it would let a
            log-scaled arm silently keep the exponential bound (CLAUDE.md #3).

    Returns:
        Ceiling in the same domain as ``reference``.
    """
    if not log_scaled:
        return ratio * reference
    return compress_magnitude_log(ratio * decompress_magnitude_log(reference))


@functools.lru_cache(maxsize=32)
def _radial_band_partition(
    h: int, w: int, num_bands: int, eps: float, device: torch.device
) -> Tensor:
    """``[H, W]`` radial band index — a function of shape alone.

    Depends on nothing per-call: not the measurement's values, not the batch,
    not which bins are observed. A training run and a validation trajectory
    both call ``band_local_magnitude_ceiling`` with the SAME ``(h, w,
    num_bands, device)`` on every step, so this is the compile-time constant
    to cache rather than rebuild on the accelerated-run hot path
    (non-negotiable 9, issue #536's follow-on). ``lru_cache`` needs every
    argument hashable, which is why this takes the plain scalars rather than
    the ``measurement`` tensor.
    """
    yy = torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2.0
    xx = torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2.0
    radius = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)
    radius = radius / radius.max().clamp_min(eps)
    return (radius * num_bands).long().clamp_(0, num_bands - 1)  # [H, W]


def band_local_magnitude_ceiling(
    measurement: Tensor,
    ratio: float,
    num_bands: int = 16,
    eps: float = 1e-8,
    *,
    log_scaled: bool,
) -> Tensor:
    """Per-coefficient magnitude ceiling referenced to its own frequency band.

    ``ratio * max|measured|`` over the WHOLE tensor is not a bound in any useful
    sense: ``max|measured|`` is the k-space DC peak. Measured on the exp_11 run's
    step-1 snapshot, ``abs_max/std = 3.52/0.095 = 37``, so a ratio of 1.3 permits
    every one of the ~88-92% unobserved coefficients to be written at ~48 sigma —
    filling that much of k-space at 48x the RMS coefficient produces exactly the
    coherent high-amplitude banding the arm's validation images show (issue #536).

    This references each coefficient to the largest measured magnitude in its own
    radial band instead. k-space magnitude falls steeply with radius, so a band-
    local ceiling is tight where it matters (the periphery) while still permitting
    the true dynamic range at the centre. Bands with no measured sample inherit the
    nearest inner band's ceiling, giving a monotone non-increasing envelope — the
    physically correct prior for an unobserved high-frequency band.

    Args:
        measurement: measured k-space ``[B, C, H, W]`` (complex or real-stacked);
            zeros are treated as unobserved. Real-stacked input is read as
            INTERLEAVED Re/Im pairs via :func:`paired_magnitude`, so the band
            reference is a true complex modulus rather than the elementwise
            ``.abs()`` that under-read it by up to sqrt(2) (issue #1281).
        ratio: multiplier on the band reference, in PHYSICAL units.
        num_bands: radial bands across the half-diagonal.
        eps: magnitude floor.
        log_scaled: whether ``measurement`` is ``log1p``-compressed
            (``data.processing.enable_log_scaling``). Required and keyword-only:
            the ratio is applied through :func:`apply_ceiling_ratio`, and getting
            this wrong is the difference between a 1.3x and a 29.8x realised
            bound on this arm's data.

    Returns:
        Ceiling broadcastable against ``measurement`` (``[B, 1, H, W]``).
    """
    if measurement.dim() < 3:
        raise ValueError(
            f"band_local_magnitude_ceiling expects at least [C, H, W], got "
            f"{tuple(measurement.shape)}."
        )
    # TRUE complex modulus per coefficient, not the elementwise |Re|,|Im|.
    # Channels collapse to C//2 here; the per-band reduction below is over the
    # channel axis anyway, so the returned [B, 1, H, W] shape is unchanged.
    mag = paired_magnitude(measurement)
    h, w = mag.shape[-2], mag.shape[-1]
    # Radial index from the k-space centre (matching fft2c's centred convention);
    # cached on shape alone, see ``_radial_band_partition``.
    band = _radial_band_partition(h, w, num_bands, eps, mag.device)

    # Per-sample, per-band max over the OBSERVED support (nonzero measurement).
    # One ``scatter_reduce`` over the whole partition rather than a per-band
    # Python loop: a per-band ``bool(...)`` test or boolean-mask gather is a
    # device->host synchronization on the training hot path (non-negotiable
    # 9) for a reduction whose SHAPE never depends on this call's data (issue
    # #536 follow-on). A band with no observed entry keeps ``ceilings``' zero
    # initialisation (``include_self=True``), so an empty band needs no
    # emptiness test at all.
    per_pixel = mag.amax(dim=1, keepdim=True) if mag.dim() >= 4 else mag.unsqueeze(1)
    flat = per_pixel.flatten(2)  # [B, 1, H*W]
    band_flat = band.flatten()  # [H*W]
    batch = flat.shape[0]
    observed_vals = flat * (flat > eps)
    index = band_flat.view(1, 1, -1).expand(batch, 1, -1)
    ceilings = flat.new_zeros((batch, 1, num_bands)).scatter_reduce(
        dim=-1, index=index, src=observed_vals, reduce="amax", include_self=True
    )

    # Monotone non-increasing envelope: an unsampled band inherits the nearest
    # inner band's ceiling rather than collapsing to zero (which would forbid ANY
    # prediction there and hard low-pass the output).
    # The running minimum over bands, skipping empty ones, is one cummin.
    masked = torch.where(ceilings > eps, ceilings, torch.full_like(ceilings, float("inf")))
    masked[..., :1] = ceilings[..., :1]
    ceilings = torch.cummin(masked, dim=-1).values

    ceiling_map = ceilings[..., band_flat].reshape(batch, 1, h, w)
    return apply_ceiling_ratio(ceiling_map, ratio, log_scaled).clamp_min(eps)
