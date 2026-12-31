"""Signals of multi-delay ASL, saturation spectra and PRF thermometry from known maps, for simulated
series. Float64 NumPy, written from the published equations and not from a fit, so a solver can be
scored on them."""

from __future__ import annotations

from typing import Any

import numpy as np

from .spectroscopy import GAMMA_H_MHZ_PER_T

__all__ = ["pcasl_difference", "prf_phase", "z_spectrum"]

#: Labelling efficiency of pCASL and the blood-brain partition coefficient (ml/g).
EFFICIENCY, PARTITION = 0.85, 0.9


def pcasl_difference(
    cbf: Any, att: Any, m0: Any, delay: float, tau: float, t1_blood: float, t1_label: float = 1.3
) -> np.ndarray:
    """Control minus label of pCASL (Buxton 1998) for flow ``cbf`` in ml/100g/min that arrives after
    ``att``; times in s. ``t1_label`` is the T1 of the labelled water in tissue, outflow included."""
    whole = 2 * EFFICIENCY * m0 / PARTITION * cbf / 6000.0 * t1_label * np.exp(-att / t1_blood)
    after = (1 - np.exp(-tau / t1_label)) * np.exp(-(delay - att) / t1_label)
    during = 1 - np.exp(-(delay + tau - att) / t1_label)
    arrived = np.where(delay >= att, after, during)
    return whole * np.where(delay + tau > att, arrived, 0.0)


def z_spectrum(m0: Any, offsets: Any, *pools: tuple[Any, Any, float]) -> np.ndarray:
    """``[O, H, W]``: ``m0`` less one Lorentzian ``(centre ppm, depth, width ppm)`` per pool."""
    lost = [sum(d / (1 + 4 * (o - c) ** 2 / w**2) for c, d, w in pools) for o in offsets]
    return m0 * (1 - np.stack(lost))


def prf_phase(heating: Any, te: float, b0: float, alpha: float = -0.01) -> Any:
    """Phase (rad) of ``heating`` in degC at the echo time ``te`` (ms) and field ``b0`` (T), for a
    shift of ``alpha`` ppm per degC."""
    return 2 * np.pi * GAMMA_H_MHZ_PER_T * b0 * alpha * te / 1000.0 * heating
