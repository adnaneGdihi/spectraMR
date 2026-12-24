"""The kind table of the sampler judge: part formulas and pass finalisers per metric kind.

Split from :mod:`spectramr.core.metrics.heldout_sampler_judge`, which owns the metric classes,
the shared pass and the registration.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import torch
from torch import Tensor

from spectramr.core.metrics.heldout_ring_judge import NAN
from spectramr.core.metrics.heldout_sampler_sums import ROW
from spectramr.core.metrics.ring_power import RINGS

SPREAD_BAND: tuple[float, float] = (0.8, 1.25)
SLOPE_TOLERANCE = 0.05
COMPOSITE_NAME = "heldout_sampler_spread_dev_unmeasured"
RINGS_CLOSED_NAME = "heldout_sampler_rings_closed"
Parts = Mapping[str, Tensor]


def _div(num: Tensor, den: Tensor) -> Tensor:
    ok = den > 0
    return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), NAN)


def _log_dev(p: Parts) -> Tensor:
    r = _div(p["num"], p["den"])
    safe = torch.where(r > 0, r, torch.ones_like(r))
    return torch.where(r > 0, safe.log().abs(), torch.where(r == 0, math.inf, NAN))


def _coherence_gap(p: Parts) -> Tensor:
    ka, kk, ab, ma, mm = (p[n] for n in ("ka", "kk", "ab", "ma", "mm"))
    ok = (kk > 0) & (ab > 0) & (mm > 0)

    def safe(t: Tensor) -> Tensor:
        return torch.where(ok, t, torch.ones_like(t))

    calibrated = (ma / safe(mm) - 1).abs() <= SLOPE_TOLERANCE
    gap = ka / torch.sqrt(safe(kk) * safe(ab)) - ma.square() / (safe(mm) * safe(ab))
    return torch.where(ok & calibrated, gap, NAN)


def _ratio(p: Parts) -> Tensor:
    return _div(p["num"], p["den"])


def _num_den(num: str, den: str | tuple[str, ...]) -> Callable[[Tensor, int], dict[str, Tensor]]:
    def parts(sums: Tensor, ring: int) -> dict[str, Tensor]:
        if isinstance(den, str):
            d = sums[ROW[den], ring]
        else:  # cross = <a,b> - <mu,a> - <mu,b> + P(mu)
            d = sums[ROW[den[0]], ring] - sums[ROW[den[1]], ring]
            d = d - sums[ROW[den[2]], ring] + sums[ROW[den[3]], ring]
        return {"num": sums[ROW[num], ring], "den": d}

    return parts


def _coherence_parts(sums: Tensor, ring: int) -> dict[str, Tensor]:
    rows = {"ka": "f_ka", "kk": "f_kk", "ab": "f_ab", "ma": "f_ma", "mm": "f_mm"}
    return {part: sums[ROW[row], ring] for part, row in rows.items()}


_CROSS = ("f_ab", "f_ma", "f_mb", "f_mm")
#: ``kind -> (name stem, registered direction, parts of the sums, finaliser)``. The raw power,
#: spread and coherence are two-sided; their registered "higher" is nominal (report only).
PartsOf = Callable[[Tensor, int], dict[str, Tensor]]
KINDS: dict[str, tuple[str, str, PartsOf, Callable[[Parts], Tensor]]] = {
    "sample_power": ("ring_sample_power_over_signal", "higher", _num_den("u_kk", "u_ab"), _ratio),
    "spread": ("ring_spread_ratio", "higher", _num_den("f_dd", _CROSS), _ratio),
    "open": ("ring_residual_open_fraction", "higher", _num_den("f_n", "u_n"), _ratio),
    "spread_log_dev": ("ring_spread_log_dev", "lower", _num_den("f_dd", _CROSS), _log_dev),
    "coherence": ("ring_coherence_gap", "higher", _coherence_parts, _coherence_gap),
    "energy": ("ring_heldout_energy_score", "lower", _num_den("es", "es_n"), _ratio),
}


def _selector_parts(sums: Tensor, ring: int = 0) -> dict[str, Tensor]:
    """Per ring: the spread's ``num``/``den``, the mean's ``<mu, y_a>``, ``P(mu)``, free bins."""
    del ring
    out: dict[str, Tensor] = {}
    for r, i in RINGS:
        spread = KINDS["spread"][2](sums, i)
        out.update({f"dd_{r}": spread["num"], f"cx_{r}": spread["den"]})
        out.update({f"ma_{r}": sums[ROW["f_ma"], i], f"mm_{r}": sums[ROW["f_mm"], i]})
        out[f"gn_{r}"] = sums[ROW["g_n"], i]
    return out


def _open_rings(p: Parts) -> Tensor:
    """``[len(RINGS)]`` bool: the rings the data gate opened on at least one pooled bin."""
    return torch.stack([p[f"gn_{r}"] > 0 for r, _ in RINGS])


def _selector(p: Parts) -> Tensor:
    devs, calibrated = [], []
    for r, _ in RINGS:
        devs.append(_log_dev({"num": p[f"dd_{r}"], "den": p[f"cx_{r}"]}))
        slope = _div(p[f"ma_{r}"], p[f"mm_{r}"])
        calibrated.append((slope - 1).abs() <= SLOPE_TOLERANCE)  # NaN slope compares False
    opened = _open_rings(p)
    dev = torch.stack(devs)
    # where, not a product: a closed ring's NaN times 0 is still NaN.
    mean = torch.where(opened, dev, torch.zeros_like(dev)).sum() / opened.sum()
    ok = (torch.stack(calibrated) | ~opened).all() & opened.any()
    return torch.where(ok, mean, NAN)


def _closed_parts(sums: Tensor, ring: int = 0) -> dict[str, Tensor]:
    del ring
    return {f"gn_{r}": sums[ROW["g_n"], i] for r, i in RINGS}


def _rings_closed(p: Parts) -> Tensor:
    return (~_open_rings(p)).sum().to(torch.float32)


KINDS["selector"] = (COMPOSITE_NAME, "lower", _selector_parts, _selector)

KINDS["rings_closed"] = (RINGS_CLOSED_NAME, "lower", _closed_parts, _rings_closed)


__all__ = [
    "COMPOSITE_NAME",
    "KINDS",
    "RINGS_CLOSED_NAME",
    "SLOPE_TOLERANCE",
    "SPREAD_BAND",
    "Parts",
]
