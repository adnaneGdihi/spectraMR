"""Pass values of ratio metrics: the ratio of pooled sums, never the mean of per-batch ratios.

A ratio metric listed in :data:`POOLED` emits ``<name>_num`` and ``<name>_den`` beside its
per-batch value, each per scored slice. The validation accumulator averages every column over
samples, so after a pass the two columns hold the pooled sums up to one shared constant, and
:func:`pool_ratio_columns` replaces the column itself with their ratio. At low SNR a mean of
per-batch ratios is biased (Jensen) and weights a batch of FLAIR slices, which carry no second
held-out repetition, like one that does.

Columns are matched with the prefixes and suffixes the validation path adds: ``val_``,
``zf_``, ``zf_delta_`` (recomputed from the pooled pair), ``_measmaps``, ``_<R>x``, ``_heldout_<R>x``. A cascade ``_mean`` (``_mean_partial``)
column is recomputed as the mean of the pooled per-rung columns, since its per-batch average
of ratios has no pooled form. A column whose pooled denominator is not positive -- no eligible
sample in the pass, e.g. a FLAIR-only split for a two-repetition metric -- reads NaN and is
logged once per name. A composite (``heldout_selector.COMPOSITES``) is the mean of its
constituents' pooled values on the same prefix and suffix, NaN when any of them is.

:data:`POOLED_RULES` is the one table of how a column is finalised: a rule names the sum
columns ``<name>_<part>`` it reads (``num``/``den`` for a plain ratio; the sampler judge's
coherence reads five) or, for a composite, the pooled names it combines.

A leaf for ``pipelines/train.py`` and ``core/cascading_validation`` to call.
"""

from __future__ import annotations

import functools
import logging
import math
import re
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from spectramr.core.metrics.change_sensitivity import CHANGE_RULES
from spectramr.core.metrics.guide_gain import POOLED_GUIDE_GAIN
from spectramr.core.metrics.heldout_ring_judge import POOLED_DEVIATION, SLICES_KEY
from spectramr.core.metrics.heldout_sampler_judge import SAMPLER_RULES
from spectramr.core.metrics.heldout_selector import COMPOSITES
from spectramr.core.metrics.input_noise_gain import POOLED_GAIN

logger = logging.getLogger(__name__)

#: ``{metric name: pooled value is |ratio - 1|}`` for the ``num``/``den`` ratio metrics.
POOLED: dict[str, bool] = {**POOLED_DEVIATION, **POOLED_GAIN, **POOLED_GUIDE_GAIN}


class PooledRule(NamedTuple):
    """How a column's pass value is built from pooled values.

    ``parts`` are the suffixes of its sum columns (``<name>_<part>``) or, when ``composite``,
    the pooled names it combines; ``finalise`` maps ``{part: value}`` to the pass value.
    """

    parts: tuple[str, ...]
    finalise: Callable[[Mapping[str, float]], float]
    composite: bool = False


def _ratio_rule(values: Mapping[str, float], deviation: bool) -> float:
    return pooled_value(values["num"], values["den"], deviation)


def _mean_rule(values: Mapping[str, float]) -> float:
    parts = list(values.values())
    return sum(parts) / len(parts)


POOLED_RULES: dict[str, PooledRule] = {
    **{
        name: PooledRule(("num", "den"), functools.partial(_ratio_rule, deviation=deviation))
        for name, deviation in POOLED.items()
    },
    **{name: PooledRule(c, _mean_rule, composite=True) for name, c in COMPOSITES.items()},
    **{
        name: PooledRule(parts, rule)
        for name, (parts, rule) in {**SAMPLER_RULES, **CHANGE_RULES}.items()
    },
}
#: Longest first, so a name never matches as the prefix of a longer one.
_NAMES: tuple[str, ...] = tuple(sorted(POOLED_RULES, key=len, reverse=True))


@functools.cache
def _parts(name: str) -> tuple[str, ...]:
    """The sum-column suffixes of ``name`` (a composite keeps the ``_num``/``_den`` guard)."""
    rule = POOLED_RULES[name]
    return ("_num", "_den") if rule.composite else tuple(f"_{p}" for p in rule.parts)
_MEAN = re.compile(r"(?P<mid>.*?)_mean(?:_partial)?$")
_logged: set[str] = set()


def _split(column: str) -> tuple[str, str, str] | None:
    """``(prefix, name, rest)`` for a column of a pooled metric, else None."""
    prefix, body = "", column
    for part in ("val_", "zf_delta_", "zf_"):
        if body.startswith(part):
            prefix, body = prefix + part, body[len(part) :]
    for name in _NAMES:
        if body == name or body.startswith(name + "_"):
            rest = body[len(name) :]
            return None if rest.startswith(_parts(name)) else (prefix, name, rest)
    return None


def _split_part(column: str) -> tuple[str, str] | None:
    """``(the column's slice-count column, part)`` for a ``_num``/``_den`` column, else None."""
    prefix, body = "", column
    for part in ("val_", "zf_"):
        if body.startswith(part):
            prefix, body = prefix + part, body[len(part) :]
    for name in _NAMES:
        for part in _parts(name):
            if body.startswith(name + part):
                rest = body[len(name + part) :]
                if rest == "" or rest.startswith("_"):
                    return f"{prefix}{SLICES_KEY}{rest}", part
    return None


def part_mean(column: str, rows: list[dict[str, Any]]) -> float | None:
    """Slice-weighted mean of a ``_num``/``_den`` column over per-batch rows, else None.

    Each row holds the batch's sum per scored slice, so weighting by the slice count makes
    numerator over denominator the exact pooled ratio, as ``pipelines/train.py`` pools it.
    """
    parsed = _split_part(column)
    if parsed is None:
        return None
    weight_key = parsed[0]
    values = [r for r in rows if r.get(column) is not None]
    if not values or any(r.get(weight_key) is None for r in values):
        return None
    pairs = [(float(r[column]), float(r[weight_key])) for r in values]
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if total > 0 else 0.0


def pooled_value(num: float, den: float, deviation: bool) -> float:
    """The ``ratio_value`` rule on pass sums: NaN unless ``den > 0``."""
    if not (math.isfinite(num) and math.isfinite(den)) or den <= 0:
        return math.nan
    ratio = num / den
    return abs(ratio - 1.0) if deviation else ratio


def _pass_value(metrics: dict[str, Any], prefix: str, name: str, rest: str) -> float | None:
    """The pooled value of ``name`` at ``prefix``/``rest``; None when a sum column is absent."""
    rule = POOLED_RULES[name]
    values: dict[str, float] = {}
    for part in rule.parts:
        if rule.composite:
            value = _pass_value(metrics, prefix, part, rest)
        else:
            value = metrics.get(f"{prefix}{name}_{part}{rest}")
        if value is None:
            return None
        values[part] = float(value)
    return rule.finalise(values)


class MissingSumsError(KeyError):
    """A pooled column arrived without the ``_num``/``_den`` sums its pass value is built from."""


def pool_ratio_columns(metrics: dict[str, Any], *, strict: bool = True) -> dict[str, Any]:
    """Replace every pooled column of ``metrics`` (in place) with its pooled pass value.

    Raises:
        MissingSumsError: (``strict``) a pooled column or cascade mean has no sums or rungs to
            pool; keeping the mean of per-batch ratios instead would be a silent fallback.
    """
    means: list[tuple[str, str, str, str]] = []
    deltas: list[tuple[str, str, str]] = []
    for column in list(metrics):
        parsed = _split(column)
        if parsed is None:
            continue
        prefix, name, rest = parsed
        if prefix.endswith("zf_delta_"):
            deltas.append((column, name, rest))
            continue
        mean = _MEAN.fullmatch(rest)
        if mean is not None:
            means.append((column, prefix, name, mean.group("mid")))
            continue
        value = _pass_value(metrics, prefix, name, rest)
        if value is None:
            if strict:
                raise MissingSumsError(f"{column!r} has no _num/_den sum columns to pool")
            continue
        metrics[column] = value
        if math.isnan(value) and column not in _logged:
            _logged.add(column)
            logger.info(
                "[VAL] %s: no pooled denominator is positive -- no sample in this pass carries "
                "the references it pools over (e.g. a FLAIR-only split), or the prediction has "
                "no power on those bins (or, for ring_coherence_gap_*, the mean failed its "
                "|b - 1| <= 0.05 calibration gate); reported as NaN.",
                column,
            )
    for column, prefix, name, mid in means:
        rung = re.compile(re.escape(f"{prefix}{name}{mid}") + r"_\d+(?:\.\d+)?x")
        values = [float(v) for k, v in metrics.items() if rung.fullmatch(k)]
        if values:
            metrics[column] = sum(values) / len(values)
        elif strict:
            raise MissingSumsError(f"{column!r} has no per-rung column to average")
    # ``val_zf_delta_<m>`` is model minus zero-filled; of the pooled values, not per batch.
    for column, name, rest in deltas:
        model, zero_filled = metrics.get(f"val_{name}{rest}"), metrics.get(f"val_zf_{name}{rest}")
        if model is not None and zero_filled is not None:
            metrics[column] = float(model) - float(zero_filled)
    return metrics


def is_pooled(column: str) -> bool:
    """Whether ``column`` is a pooled ratio (or composite) column, read from its sums."""
    return _split(column) is not None


def pooled_column(column: str, sums: dict[str, Any]) -> float:
    """``column``'s value from ``sums`` (summed ``_num``/``_den`` columns, e.g. one subject's).

    Raises:
        KeyError: ``sums`` lacks the ``_num``/``_den`` columns ``column`` is built from.
    """
    unset = object()
    pooled = pool_ratio_columns({**sums, column: unset}, strict=False)
    if pooled[column] is unset:
        raise MissingSumsError(f"{column!r} has no _num/_den sum columns to pool")
    return float(pooled[column])


__all__ = [
    "POOLED",
    "POOLED_RULES",
    "MissingSumsError",
    "PooledRule",
    "is_pooled",
    "part_mean",
    "pool_ratio_columns",
    "pooled_column",
    "pooled_value",
]
