"""Mask-reading metrics on an off-grid arm: relabelled to the coverage partition, or refused.

On a Cartesian arm the validation mask is the measured support. On an off-grid arm it is
the rung's ``grid_coverage`` -- the grid bins the trajectory prefix informs by
interpolation, none of them measured -- so a metric named for measured and unmeasured
bins would report a split the arm does not have. Those whose arithmetic still means
something over covered and uncovered bins are emitted under a coverage label; those that
need the masked bins to *be* the measurement are refused. Rung-0 coverage is a disc, so
the corners are uncovered bins with non-zero truth, and the uncovered band is defined at
every rung.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

__all__ = [
    "OFFGRID_REFUSED_PREFIXES",
    "offgrid_bases",
    "offgrid_label",
    "offgrid_refused",
    "relabel_offgrid_metrics",
]

#: Metrics with no off-grid meaning: each reads the masked bins as ``y`` itself (a
#: residual against it, its noise level, or a noise draw on it), and a gridded bin is
#: an interpolation of correlated samples.
OFFGRID_REFUSED_PREFIXES: tuple[str, ...] = (
    "ndcr",
    "unobservable_",
    "ring_input_noise_gain_",
    "ring_guide_gain_",
    "ring_guide_error_gap_",
    "heldout_sampler_",
)

#: Token renames, applied in one pass so a replacement is never re-read.
_TOKENS: dict[str, str] = {
    "unmeasured": "uncovered",
    "measured": "covered",
    "unacquired_bin": "uncovered_bin",
    "acquired_bin": "covered_bin",
    "null_band": "uncovered_band",
    "eta_null": "eta_uncovered",
    "nse_hall": "nse_hall_uncovered",
    "fabrication_excess": "fabrication_excess_uncovered",
}
_TOKEN_RE = re.compile("|".join(sorted(map(re.escape, _TOKENS), key=len, reverse=True)))

#: Appended when no token names the partition, so no off-grid column shares a Cartesian name.
_SUFFIX = "_offgrid"

_PREFIXES = ("val_", "zf_delta_", "zf_")


def _base(key: str) -> str:
    for prefix in _PREFIXES:
        key = key.removeprefix(prefix)
    return key


def offgrid_refused(key: str) -> bool:
    """Whether the metric behind ``key`` has no meaning on an off-grid arm."""
    return _base(key).startswith(OFFGRID_REFUSED_PREFIXES)


def offgrid_label(key: str) -> str:
    """``key`` relabelled to the covered/uncovered partition."""
    label = _TOKEN_RE.sub(lambda match: _TOKENS[match.group(0)], key)
    return label if label != key else key + _SUFFIX


def offgrid_bases(names: Iterable[str], mask_reading: Iterable[str]) -> list[str]:
    """``names`` with each mask-reading base under its coverage label, for the ``_mean`` pooling.

    A refused name is dropped: the measurement-aware pass has already raised on it.
    """
    reading = set(mask_reading)
    return [
        offgrid_label(name) if name in reading else name
        for name in names
        if not (name in reading and offgrid_refused(name))
    ]


def relabel_offgrid_metrics(
    metrics: Mapping[str, object], declared: Iterable[str] = ()
) -> dict[str, object]:
    """``metrics`` under coverage labels; raises on a refused metric that was computed.

    Args:
        metrics: the measurement-aware pass's output (and its pooling sums).
        declared: names the arm configured, checked for refused ones even if absent here.
    """
    refused = sorted({k for k in (*metrics, *declared) if offgrid_refused(k)})
    if refused:
        raise ValueError(
            f"{refused} read the masked bins as the measurement, and on an off-grid arm "
            "the mask is the trajectory's grid coverage, which interpolates samples and "
            "measures none. Drop them from metrics.compute on this arm."
        )
    return {offgrid_label(k): v for k, v in metrics.items()}
