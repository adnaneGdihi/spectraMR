"""Report-time protocol checks: seeds (H6), shift tags (H7), effective robustness (H8).

Host-side, once per report or campaign; plain Python and one small least-squares fit per axis.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.config.schemas.enums import ShiftAxis
from spectramr.config.schemas.evaluation_protocol import (
    MIN_BASELINES,
    MIN_SEEDS,
    EvaluationProtocolSchema,
    ShiftTuple,
)
from spectramr.domain.exceptions import ConfigurationError


def shift_column(axis: ShiftAxis) -> str:
    return f"shift_{axis.value}"


def refuse_final_with_fewer_seeds(
    protocol: EvaluationProtocolSchema, seeds_per_group: Mapping[str, int]
) -> None:
    """Under ``protocol.final`` raise when any replicate group has fewer than ``min_seeds`` seeds."""
    if not protocol.final:
        return
    short = {g: n for g, n in seeds_per_group.items() if n < protocol.min_seeds}
    if short:
        raise ConfigurationError(
            f"a final evaluation needs at least min_seeds={protocol.min_seeds} seeds per replicate "
            f"group; short: {short}. Run more seeds, or drop `final`."
        )


def n_seeds_column(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Add ``n_seeds`` (distinct seeds per method) to every row and mark methods under ``MIN_SEEDS``."""
    seeds: dict[Any, set[Any]] = {}
    for r in rows:
        seeds.setdefault(r["method"], set()).add(r["seed"])
    return [
        {
            **r,
            "n_seeds": len(seeds[r["method"]]),
            "under_seeded": len(seeds[r["method"]]) < MIN_SEEDS,
        }
        for r in rows
    ]


def stamp_shift_tuple(row: Mapping[str, Any], shift: ShiftTuple) -> dict[str, Any]:
    """Return ``row`` plus one ``shift_<axis>`` column per ``ShiftAxis`` (``None`` = not stamped)."""
    return {**row, **{shift_column(a): getattr(shift, a.value) for a in ShiftAxis}}


@dataclass(frozen=True)
class EffectiveRobustness:
    """ER per method for one axis and the baseline fit it was measured against."""

    er: dict[str, float]
    slope: float
    intercept: float


def _transform(x: torch.Tensor, bounded_unit_interval: bool) -> torch.Tensor:
    if not bounded_unit_interval:
        return x
    if ((x <= 0) | (x >= 1)).any():
        raise ConfigurationError("a metric bounded in (0, 1) has a score outside the open interval")
    return torch.logit(x)


def effective_robustness(
    id_scores: Mapping[str, float],
    ood_scores: Mapping[str, float],
    baselines: tuple[str, ...],
    *,
    bounded_unit_interval: bool,
) -> EffectiveRobustness:
    """ER = T(OOD) - beta_hat(T(ID)); beta_hat is a linear fit over ``baselines``.

    T is the logit for metrics bounded in (0, 1) and the identity otherwise (PSNR).
    """
    if len(set(baselines)) < MIN_BASELINES:
        raise ConfigurationError(
            f"effective robustness needs at least {MIN_BASELINES} baselines to fit a line; got {len(set(baselines))}."
        )
    names = list(id_scores)
    if missing := [m for m in (*names, *baselines) if m not in id_scores or m not in ood_scores]:
        raise ConfigurationError(
            f"methods without both an ID and an OOD score: {sorted(set(missing))}"
        )
    x = _transform(
        torch.tensor([id_scores[m] for m in names], dtype=torch.float64), bounded_unit_interval
    )
    y = _transform(
        torch.tensor([ood_scores[m] for m in names], dtype=torch.float64), bounded_unit_interval
    )
    idx = torch.tensor([names.index(b) for b in baselines])
    xb, yb = x[idx], y[idx]
    xc = xb - xb.mean()
    if float(xc.pow(2).sum()) == 0.0:
        raise ConfigurationError("the baselines share one ID score, so no line can be fitted")
    slope = float((xc * (yb - yb.mean())).sum() / xc.pow(2).sum())
    intercept = float(yb.mean() - slope * xb.mean())
    er = (y - (intercept + slope * x)).tolist()
    return EffectiveRobustness(dict(zip(names, er, strict=True)), slope, intercept)
