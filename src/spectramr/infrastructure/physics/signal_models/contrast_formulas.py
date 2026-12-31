r"""Magnitude of a contrast from tissue maps and its settings, differentiable, one formula a
sequence family. A contrast without a formula here is refused.

Every formula is for a 90 degree excitation and :math:`TE \ll TR`; diffusion weighting multiplies
it by :math:`e^{-b\,\mathrm{ADC}}`. No formula exists for a gradient echo (it needs
:math:`T_2^*`), an echo train, an echo-planar readout, arterial spin labelling or a scan after
contrast agent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from spectramr.infrastructure.physics.adjoint_sequence import (
    steady_state_ir_se_signal,
    steady_state_se_signal,
)

__all__ = [
    "CONTRAST_FORMULAS",
    "contrast_signal",
    "follows_formula",
    "formula_of",
    "register_contrast_formula",
]

#: ``(t1, t2, pd, tr, te, ti)`` to the magnitude without diffusion weighting; times in ms.
CONTRAST_FORMULAS: dict[str, Callable[..., torch.Tensor]] = {}


def register_contrast_formula(name: str) -> Callable[[Callable], Callable]:
    def add(formula: Callable) -> Callable:
        if name in CONTRAST_FORMULAS:
            raise ValueError(f"contrast formula {name!r} is registered twice")
        CONTRAST_FORMULAS[name] = formula
        return formula

    return add


@register_contrast_formula("spin_echo")
def _spin_echo(t1, t2, pd, tr, te, ti):
    return steady_state_se_signal(t1, t2, pd, tr=tr, te=te)


@register_contrast_formula("inversion_recovery")
def _inversion_recovery(t1, t2, pd, tr, te, ti):
    return steady_state_ir_se_signal(t1, t2, pd, tr=tr, te=te, ti=ti).abs()


@register_contrast_formula("fast_spin_echo")
def _fast_spin_echo(t1, t2, pd, tr, te, ti):
    """The effective echo time's spin echo, inverted where ``ti`` > 0; the train's blur is left out."""
    echo = _spin_echo(t1, t2, pd, tr, te, ti)
    return torch.where(ti > 0, _inversion_recovery(t1, t2, pd, tr, te, ti), echo)


def _family_and_reason(row: Mapping[str, Any]) -> tuple[str, str | None]:
    name = row.get("family", "spin_echo")
    name = name if isinstance(name, str) else name[0]
    return name, next((k for k in ("asl", "minutes") if k in row), None)


def follows_formula(row: Mapping[str, Any]) -> bool:
    """Whether :func:`formula_of` has one for the row."""
    name, reason = _family_and_reason(row)
    return reason is None and name in CONTRAST_FORMULAS


def formula_of(row: Mapping[str, Any]) -> str:
    """The formula of an ``acquisition_params`` row; a row without ``family`` is a spin echo."""
    name, reason = _family_and_reason(row)
    if not follows_formula(row):
        raise ValueError(
            f"no signal formula for a contrast of family {name!r}"
            + (f" with {reason!r}" if reason else "")
            + f"; formulas exist for {sorted(CONTRAST_FORMULAS)}. List the others out with "
            "training.multi_parameter.universal.*.contrasts."
        )
    return name


def contrast_signal(
    maps: Mapping[str, torch.Tensor], kinds: Sequence[str], params: torch.Tensor
) -> torch.Tensor:
    """``[B, M, H, W]``: ``params`` ``[B, M, 4]`` of TR, TE, TI (ms) and b (s/mm^2), one formula
    name per contrast, ``maps`` ``[B, 1, H, W]`` (``t1_ms``, ``t2_ms``, ``pd``, ``adc``)."""
    t1, t2, pd = maps["t1_ms"], maps["t2_ms"], maps["pd"]
    adc = maps.get("adc")
    out = []
    # One term a contrast: the families differ, and M is the handful a session holds.
    for i, name in enumerate(kinds):
        tr, te, ti, b = (params[:, i, k][:, None, None, None] for k in range(4))
        signal = CONTRAST_FORMULAS[name](t1, t2, pd, tr, te, ti)
        if adc is not None:
            signal = signal * torch.exp(-b * adc)
        out.append(signal)
    return torch.cat(out, dim=1)
