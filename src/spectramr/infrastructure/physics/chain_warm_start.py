"""Warm starts for the chain fit: invert an axis's declared severity to an initial theta."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY

__all__ = ["acquisition_warm_start", "warm_start_theta"]


def warm_start_theta(axis: str, target_value: float, *, param: str | None = None) -> float:
    """Invert the axis's declared affine severity; clamped to ``[0, 1]``.

    ``PhysicalParam.value_at`` is affine, so this inverse is exact where the target
    lies inside the declared range and saturates outside it. Handles decreasing
    parameters (e.g. ``complex_gaussian``'s SNR, 40 dB -> 2 dB) because the span is
    signed.

    Only meaningful when ``target_value`` is expressed in the axis's OWN declared
    units. It is not a general warm start for arbitrary no-reference attributes --
    inverting a blur severity in pixels against a Tenengrad variance is a category
    error.
    """
    spec = DEGRADATION_REGISTRY[axis].severity
    if param is None:
        p = spec.primary
    else:
        p = next((q for q in spec.params if q.name == param), None)
        if p is None:
            declared = ", ".join(q.name for q in spec.params)
            raise KeyError(
                f"{param!r} is not a declared parameter of {axis!r} (declared: {declared})"
            )
    span = p.at_theta_max - p.at_theta_min
    if span == 0.0:
        return 0.0
    theta = (float(target_value) - p.at_theta_min) / span
    return float(min(1.0, max(0.0, theta)))


def acquisition_warm_start(
    axes: Sequence[str],
    snr_delta_db: float,
    *,
    default: float = 0.5,
) -> list[float]:
    """``theta0`` with the noise axis set from an acquisition-derived SNR prediction.

    The noise axis is DISCOVERED from the registry -- any axis whose declared primary
    parameter is an SNR in dB -- rather than matched against a hardcoded name. A
    hardcoded ``"complex_gaussian"`` would silently stop applying the prior the moment
    a chain used a different noise operator, and nothing would report it.

    ``snr_delta_db`` is the predicted change relative to the axis's own CLEAN endpoint
    (``at_theta_min``), so a -20 dB prediction on a 40 dB clean endpoint targets 20 dB
    and inverts to the theta that realises it. Non-noise axes keep ``default``: the
    acquisition says nothing about how much motion or blur to expect.
    """
    out: list[float] = []
    for axis in axes:
        primary = DEGRADATION_REGISTRY[axis].severity.primary
        if primary.name == "snr" and primary.units == "dB":
            out.append(warm_start_theta(axis, primary.at_theta_min + float(snr_delta_db)))
        else:
            out.append(float(default))
    return out
