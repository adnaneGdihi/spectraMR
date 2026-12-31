r"""How small a change an estimator can show, from two real repetitions and an injected change.

For blob :math:`i` of :mod:`change_probe`, :math:`d_i` is the difference between the readouts of
the two visits with no change, :math:`g_i` the response to the injected one over its true size, and
:math:`I_i` its information. Pooled over a pass:

* ``change_gain``: mean :math:`g`; the raw data has 1, an estimator that shrinks is below 1.
* ``change_gain_spread``: standard deviation of :math:`g` over blobs.
* ``change_null_sd``: standard deviation of :math:`d`. Low is not good by itself: a constant
  output reads 0.
* ``change_mdc``: :math:`1.96\,\mathrm{sd}(d)/|\bar g|`, the gain-corrected detectable change;
  ``change_mdc_input`` is that of the raw data and ``change_mdc_floor`` the thermal-noise bound.
* ``change_efficiency``: :math:`|\bar g|/\mathrm{sd}(z)` with :math:`z=d\sqrt I`. By
  Cramér-Rao :math:`\mathrm{var}(z_i)\ge g_i^2`, so it is at most 1 up to sampling error for a
  locally unbiased response; ``change_efficiency_input`` (raw data) is below 1 only by motion,
  drift and noise that is not white.

``pair_*`` are the same for the difference-first pair (``physics.pair_difference``). ``pair_error``
and ``single_error`` are noise-corrected errors against the unread repetition.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor

from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.heldout_ring_judge import SLICES_KEY
from spectramr.core.metrics.registry import register_metric

__all__ = ["CHANGE_METRICS", "CHANGE_RULES", "PAIR_METRICS", "Z95", "change_sum_columns"]

Z95 = 1.959963984540054
_Sums = Mapping[str, float]


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else math.nan


def _sd(s: _Sums, x: str) -> float:
    """Standard deviation from ``n``, ``x`` (sum) and ``xx`` (sum of squares)."""
    if not s["n"] > 0:
        return math.nan
    mean = s[x] / s["n"]
    return math.sqrt(max(s[2 * x] / s["n"] - mean * mean, 0.0))


def _gain(s: _Sums, g: str) -> float:
    return _ratio(s[g], s["n"])


def _mdc(s: _Sums, d: str, g: str) -> float:
    return _ratio(Z95 * _sd(s, d), abs(_gain(s, g)))


def _efficiency(s: _Sums, z: str, g: str) -> float:
    return _ratio(abs(_gain(s, g)), _sd(s, z))


_Rule = Callable[[_Sums], float]
#: ``name -> (sum parts, value from the sums, direction)``. Parts: ``n`` blobs; ``g`` gain; ``d``,
#: ``r``, ``p`` null difference of the estimator, the raw data and the pair; ``z``, ``y``, ``q`` the
#: same times ``sqrt(I)``; ``h`` pair gain; ``f`` ``1/I``; ``e``, ``k``, ``s`` error energies. A
#: doubled letter is the sum of squares.
_KINDS: dict[str, tuple[tuple[str, ...], _Rule, str]] = {
    "change_gain": (("n", "g"), lambda s: _gain(s, "g"), "higher"),
    "change_gain_spread": (("n", "g", "gg"), lambda s: _sd(s, "g"), "lower"),
    "change_null_sd": (("n", "d", "dd"), lambda s: _sd(s, "d"), "lower"),
    "change_mdc": (("n", "g", "d", "dd"), lambda s: _mdc(s, "d", "g"), "lower"),
    "change_mdc_input": (("n", "r", "rr"), lambda s: Z95 * _sd(s, "r"), "lower"),
    "change_mdc_floor": (("n", "f"), lambda s: Z95 * math.sqrt(_ratio(s["f"], s["n"])), "lower"),
    "change_efficiency": (("n", "g", "z", "zz"), lambda s: _efficiency(s, "z", "g"), "higher"),
    "change_efficiency_input": (("n", "y", "yy"), lambda s: _ratio(1.0, _sd(s, "y")), "higher"),
    "pair_change_gain": (("n", "h"), lambda s: _gain(s, "h"), "higher"),
    "pair_change_mdc": (("n", "h", "p", "pp"), lambda s: _mdc(s, "p", "h"), "lower"),
    "pair_change_efficiency": (
        ("n", "h", "q", "qq"),
        lambda s: _efficiency(s, "q", "h"),
        "higher",
    ),
    "pair_error": (("e", "s"), lambda s: _ratio(s["e"], s["s"]), "lower"),
    "single_error": (("k", "s"), lambda s: _ratio(s["k"], s["s"]), "lower"),
}
#: The names that need ``validation.scoring.change_probe.pair_difference``.
PAIR_METRICS: frozenset[str] = frozenset(n for n in _KINDS if not n.startswith("change_"))
#: ``{name: (sum-column parts, pass value)}`` for ``pooled_ratio``.
CHANGE_RULES: dict[str, tuple[tuple[str, ...], _Rule]] = {
    name: (parts, rule) for name, (parts, rule, _) in _KINDS.items()
}


class _ChangeMetric:
    """One batch's value of a change metric, from the sums the validation seam measured."""

    name = ""

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: Any,
    ) -> Tensor:
        ctx = resolve_context(context, kwargs)
        ctx.require(self.name, "change_sums")
        sums = ctx.change_sums or {}
        parts, rule = CHANGE_RULES[self.name]
        if missing := [p for p in parts if p not in sums]:
            raise ValueError(
                f"{self.name} needs the sums {missing}; the seam did not measure them."
            )
        return torch.tensor(rule(sums), dtype=torch.float32)


CHANGE_METRICS: dict[str, type[_ChangeMetric]] = {
    name: register_metric(
        name,
        requires_reference=False,
        needs=("change_sums", "pred_alt", "heldout_a"),
        direction=direction,
    )(type(f"_{name}", (_ChangeMetric,), {"name": name, "__doc__": f"``{name}``."}))
    for name, (_, _, direction) in _KINDS.items()
}


def change_sum_columns(names: tuple[str, ...], sums: _Sums, slices: int) -> dict[str, float]:
    """``<name>_<part>`` per scored slice for the change metrics in ``names``, plus the slices."""
    wanted = [n for n in names if n in CHANGE_RULES]
    if not wanted:
        return {}
    out = {f"{n}_{p}": sums[p] / slices for n in wanted for p in CHANGE_RULES[n][0]}
    return {**out, SLICES_KEY: float(slices)}
