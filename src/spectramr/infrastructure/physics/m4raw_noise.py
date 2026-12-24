"""Measured M4Raw thermal-noise model and the R2R recorruption it feeds.

Recorrupted-to-Recorrupted (Pang et al., CVPR 2021) trains a denoiser from a
SINGLE noisy acquisition ``y = x + n`` by splitting it into two halves that are
statistically independent given the clean image::

    input  = y + alpha * z
    target = y - z / alpha            z ~ CN(0, Sigma_n), fresh per sample

    Cov(input, target) = Sigma_n - (alpha / alpha) * Sigma_n = 0

Jointly Gaussian and uncorrelated implies independent, so ``E[target | input]``
is ``x`` and the L1/L2 minimiser is the CLEAN image -- from one excitation and
no clean reference.

The construction is exact only when ``Sigma_z == Sigma_n``. That is why the
covariance below is *measured* rather than assumed, and why it is stored as the
quantity that was actually observed (a difference of two repetitions) with the
conversion to a single repetition spelled out rather than folded in.

Scope, stated honestly: the constant was measured on 7 subjects from one M4Raw
study series (20220610xx). Receiver gain may differ elsewhere in the corpus.
Re-measure with ``estimate_covariance_from_repetitions`` before extending any
claim beyond that series.
"""

from __future__ import annotations

import functools

import torch

from spectramr.config.schemas.data import M4RAW_DATASET_TYPES

#: Coil count this covariance describes. M4Raw is a 4-channel head coil.
M4RAW_NUM_COILS = 4


# Pooled Hermitian covariance E[d d^H] of the PHASE-ALIGNED difference of two
# repetitions, d = rep_j * exp(-i*phi) - rep_0, measured over 32 repetition
# pairs (13 T1 + 12 T2 + 7 FLAIR, 7 subjects) on the outer k-space band with the
# centre excluded. Units are raw scanner units, matching the k-space the M4Raw
# dataset serves before any normalization.
#
# Three properties of this matrix are load-bearing and were each verified:
#
# * CIRCULARITY. Per coil, var(re)/var(im) in [0.9998, 1.0009] and
#   corr(re, im) in [-0.0005, 0.0002]. The noise is proper complex Gaussian, so
#   one complex covariance describes it completely.
# * CONTRAST INDEPENDENCE. Per-contrast sigmas deviate from the pooled value by
#   at most 1.0 %, below the 2.5 % within-contrast scatter -- because
#   samplingBandwidth is 31.25 kHz for all three contrasts and thermal noise is
#   sigma^2 ~ 4 k_B T R df. TR/TE/flip/ETL shape the SIGNAL, never the variance.
#   One matrix therefore serves T1, T2 and FLAIR alike.
# * COMPLEX INTER-COIL COUPLING. Max off-diagonal |rho| = 0.250 (coils 0-3),
#   carrying ~55 deg of phase. A real-only covariance would reproduce just 57 %
#   of that coupling, so the imaginary part is not decorative and a per-coil
#   independent draw would be the wrong noise model.
_DIFF_COV_REAL: tuple[tuple[float, ...], ...] = (
    (57.068, -2.463, -2.728, 8.401),
    (-2.463, 42.632, 12.897, -5.519),
    (-2.728, 12.897, 65.074, -0.415),
    (8.401, -5.519, -0.415, 60.121),
)
_DIFF_COV_IMAG: tuple[tuple[float, ...], ...] = (
    (0.000, -3.159, -2.788, 12.005),
    (3.159, 0.000, -1.055, -3.945),
    (2.788, 1.055, 0.000, 1.239),
    (-12.005, 3.945, -1.239, 0.000),
)

#: ``Sigma_diff = 2 * Sigma_1rep``.
#:
#: A single repetition has per-component variance ``sigma^2``, hence complex
#: variance ``E|n|^2 = 2 sigma^2``. The difference of two INDEPENDENT
#: repetitions doubles that: ``E|d|^2 = 4 sigma^2``. So the single-repetition
#: covariance is the measured difference covariance halved -- and the per-coil
#: per-component sigma is ``sqrt(Sigma_diff[k, k]) / 2``, which reproduces the
#: measured (3.777, 3.265, 4.033, 3.877).
#:
#: This factor is the one number in the module that cannot be got wrong
#: quietly. Halving it twice would give ``Sigma_z = Sigma_n / 2``, leaving
#: ``Cov(input, target) = Sigma_n / 2 != 0``; training would still converge, to
#: a fixed point part-way to the identity map. ``test_m4raw_noise.py`` pins it
#: against the measured per-coil sigmas AND against a closed loop (differencing
#: two sampled repetitions must reproduce ``Sigma_diff``).
_DIFF_TO_SINGLE_REP = 0.5


def measured_difference_covariance(
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """The covariance as measured: ``E[d d^H]`` for a phase-aligned rep pair."""
    # The literal is built on the CPU, not the ambient default device (a meta build has no data).
    real = torch.tensor(_DIFF_COV_REAL, dtype=torch.float64, device="cpu")
    imag = torch.tensor(_DIFF_COV_IMAG, dtype=torch.float64, device="cpu")
    return torch.complex(real, imag).to(device=device, dtype=dtype)


def single_repetition_covariance(
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """``Sigma_n`` for ONE repetition -- the covariance R2R must match."""
    return measured_difference_covariance(device=device, dtype=dtype) * _DIFF_TO_SINGLE_REP


@functools.cache
def committed_raw_sigma() -> float:
    """``sqrt(trace(Sigma_1rep) / C)`` in raw scanner units, computed once on the CPU."""
    sigma2 = single_repetition_covariance(device="cpu", dtype=torch.complex128)
    return float(torch.diagonal(sigma2).real.mean().sqrt())


def committed_noise_sigma(
    kspace_scale: torch.Tensor, num_coils: int, dataset_type: str
) -> torch.Tensor:
    """Per-sample complex noise std of one repetition, in the normalised k-space's units.

    ``sqrt(trace(Sigma_1rep) / C) / kspace_scale``: the coil-mean ``E|n|^2`` of the
    committed matrix, carried through the loader's percentile divide the same way
    recorrupted inference carries it. This is the ``sigma`` a Wiener DC layer
    compares the coil-mean measured power against, before any ``log1p``. Runs every
    step, so it is one device-side divide by a cached constant, with no host sync.

    Args:
        kspace_scale: ``[B]`` (or scalar) scale the loader divided the raw k-space by
            (floored at ``eps`` by ``KSpaceNormalizationSpec``, so never zero).
        num_coils: Physical coils in the served k-space; must be :data:`M4RAW_NUM_COILS`.
        dataset_type: The arm's ``data.dataset_type``; must be an M4Raw type, since a
            4-coil dataset from another scanner has a different noise covariance.

    Raises:
        ValueError: on a dataset or coil count the committed matrix does not describe.
    """
    if dataset_type not in M4RAW_DATASET_TYPES:
        raise ValueError(
            f"the committed noise covariance was measured on M4Raw; data.dataset_type is "
            f"{dataset_type!r}, not one of {sorted(M4RAW_DATASET_TYPES)}. Use "
            "physics.data_consistency.noise_sigma_source: estimate for this arm."
        )
    if int(num_coils) != M4RAW_NUM_COILS:
        raise ValueError(
            f"the committed M4Raw noise covariance describes {M4RAW_NUM_COILS} coils, "
            f"the served k-space has {num_coils}; it cannot set this arm's DC noise level."
        )
    scale = torch.as_tensor(kspace_scale).reshape(-1).to(torch.float32)
    return committed_raw_sigma() / scale


def coil_sigmas(device: torch.device | str | None = None) -> torch.Tensor:
    """Per-coil, per-component sigma of one repetition (the reported numbers)."""
    diag = measured_difference_covariance(device=device, dtype=torch.complex128).diagonal()
    return (diag.real.sqrt() / 2.0).float()


def estimate_covariance_from_repetitions(
    rep_a: torch.Tensor,
    rep_b: torch.Tensor,
    support_mask: torch.Tensor,
) -> torch.Tensor:
    """Re-measure ``Sigma_n`` from a phase-aligned repetition pair.

    Both repetitions carry the same signal, so their difference is pure noise
    once a single global phase offset (B0/frequency drift between excitations,
    which permanent low-field magnets show) is removed. The result is halved to
    undo the variance doubling of the difference.

    Args:
        rep_a: Complex k-space ``(..., C, H, W)``.
        rep_b: A second repetition of the same slice, same shape.
        support_mask: Sampled-support mask, broadcastable to ``(H, W)``.

    Returns:
        The ``(C, C)`` complex Hermitian single-repetition covariance.
    """
    if rep_a.shape != rep_b.shape:
        raise ValueError(f"repetition shapes differ: {tuple(rep_a.shape)} vs {tuple(rep_b.shape)}")
    a = rep_a.to(torch.complex128)
    b = rep_b.to(torch.complex128)
    mask = support_mask.to(a.device)
    phi = torch.angle(torch.sum(torch.conj(a[..., mask]) * b[..., mask]))
    diff = b * torch.exp(-1j * phi) - a
    return _coil_covariance(diff, mask) * _DIFF_TO_SINGLE_REP


def _coil_covariance(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sample covariance ``E[x x^H]`` across coils, over the masked points.

    Boolean fancy-indexing collapses a different number of trailing axes for a
    1-D mask (over the phase-encode columns) than for a 2-D one (over ``H, W``),
    so the coil axis lands in a different place for each. Moving coils to the
    front FIRST makes the reduction independent of the mask's rank -- indexing
    after the move was an off-by-one that silently mixed the readout axis into
    the coil axis and returned a near-uniform, wrong matrix.
    """
    c = x.shape[-3]
    flat = x.movedim(-3, 0).reshape(c, -1, *x.shape[-2:])
    sel = flat[..., mask].reshape(c, -1)
    return sel @ sel.conj().T / sel.shape[1]


__all__ = [
    "M4RAW_NUM_COILS",
    "coil_sigmas",
    "committed_noise_sigma",
    "estimate_covariance_from_repetitions",
    "measured_difference_covariance",
    "single_repetition_covariance",
]
