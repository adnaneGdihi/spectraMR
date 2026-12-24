r"""The one SNR convention for complex AWGN: a declared SNR in dB is a **power** ratio.

.. math::
    \mathrm{SNR}_{\mathrm{dB}} = 10 \log_{10} \frac{E|s|^2}{E|\eta|^2},\qquad
    \eta = n_r + i\, n_i,\ n_{r,i} \sim \mathcal{N}(0, \sigma^2)

Complex noise carries ``E|eta|^2 = 2 sigma^2``, so the per-component std is
``rms / 10^(snr_db / 20) / sqrt(2)``. Every complex-noise path that takes a declared SNR
(the digital twin's receiver noise, the D1 / D28 registry axes, Sim2Rank's ODM) calls
:func:`complex_noise_std`, so a twin-vs-sweep comparison at one declared SNR sees one noise level.
"""

from __future__ import annotations

import torch

__all__ = ["LEGACY_TWIN_SNR_OFFSET_DB", "SNR_CONVENTION", "complex_noise_std"]

#: Stamped into provenance wherever a declared SNR is applied.
SNR_CONVENTION = "power_db"

#: 10*log10(2) to 4 decimals: how far below its declared value the twin's receiver noise
#: realised before ``power_db`` (it read the SNR as amplitude). Declared twin SNRs, their
#: defaults and the clean anchor were lowered by it, so no run's realised noise moved.
LEGACY_TWIN_SNR_OFFSET_DB = 3.0103


def complex_noise_std[T: (torch.Tensor, float)](signal_rms: T, snr_db: T | float) -> T:
    """Per-component (real and imaginary) noise std realising a power SNR of ``snr_db``.

    Args:
        signal_rms: RMS of the signal the SNR is referenced to (tensor or float).
        snr_db: Declared SNR in dB, as signal power over total complex noise power.

    Returns:
        The std to scale each of the two real Gaussian components by.
    """
    return signal_rms / (10 ** (snr_db / 20.0)) / (2.0**0.5)
