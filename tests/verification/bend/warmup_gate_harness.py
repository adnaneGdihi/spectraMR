"""Facts, Python observations and Bend encoding for the ``contribute/warmup_gate`` differential.

Every fact comes from production code: the weight table from ``build_loss_weight_table``,
the default set from ``LEGACY_WARMUP_LOSSES``, schema defaults from the table's own
fallback, liveness from ``reporting.is_active`` and authorship from the frozen config's
``model_fields_set``. The observation calls the real readers and refusals.
"""

from __future__ import annotations

import random
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from spectramr.config.schemas.loss import LossConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies import pipeline_strategy
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.models.losses import weights
from spectramr.models.losses.computers import unified_vae
from spectramr.models.losses.reporting import is_active
from spectramr.models.losses.weights import (
    LEGACY_WARMUP_LOSSES,
    LossWeightTable,
    canonical_loss_name,
)

REPO = Path(__file__).resolve().parents[3]
AUTHORED = frozenset({"warmup_losses", "warmup_iterations"})
WEIGHTS = (0.0, 0.1, 0.5, 1.0, 2.0)
NOWHERE = "b4_declared_nowhere"
# Outcome codes, as the cases file encodes them.
NEEDS_ITERATION, RAISE, NO_WEIGHT, ADMIT, REFUSE = 0, 1, 2, 0, 1

#: Fact rows: ("w", call, it, wi, d, written, sched, entry) and ("r", authored, wi, terms).
Row = tuple


class Vals:
    """One id per distinct nonzero float, shared by the facts and the observations."""

    def __init__(self) -> None:
        self.ids: dict[float, int] = {}

    def __call__(self, x: float) -> int:
        return 0 if x == 0.0 else self.ids.setdefault(float(x), len(self.ids) + 1)


def iterations(wi: int) -> list[int]:
    """The window's edges: {0, W-1, W, W+1}, and {0, 1} for a closed window."""
    return sorted({0, 1} if wi <= 0 else {0, wi - 1, wi, wi + 1})


def authored(losses: Any) -> bool:
    fields = getattr(getattr(losses, "reconstruction", None), "model_fields_set", None)
    return bool(isinstance(fields, (set, frozenset)) and AUTHORED & fields)


def weight_row(table: LossWeightTable, losses: Any, name: str, call: str, it: int | None,
               sched: dict[str, float], vid: Vals) -> Row:  # fmt: skip
    canon = canonical_loss_name(name)
    spec = table.get(canon)
    if spec is not None:
        entry = ("Declared", spec.enabled, vid(spec.weight))
    elif (fallback := weights._schema_defaults().get(canon)) is not None:
        entry = ("SchemaDefault", None, vid(fallback[1]))
    else:
        entry = ("Nowhere", None, None)
    written = getattr(getattr(losses, "reconstruction", None), "warmup_losses", None)
    has = None if written is None else canon in table.warmup_losses
    s = sched.get(canon)
    return ("w", call, it, table.warmup_iterations, canon in LEGACY_WARMUP_LOSSES, has,
            None if s is None else vid(s), entry)  # fmt: skip


def observe_weight(table: LossWeightTable, name: str, call: str, it: int | None,
                   sched: dict[str, float], vid: Vals) -> int:  # fmt: skip
    strat = SimpleNamespace(
        _weight_table=table,
        loop_state=LoopState(iteration=it or 0, loss_weight_overrides=dict(sched)),
    )
    strat._live_weight_is_declared = partial(BaseTrainingStrategy._live_weight_is_declared, strat)
    try:
        if call == "Live":
            w = BaseTrainingStrategy._live_loss_weight(strat, name)
        elif it is None:
            w = BaseTrainingStrategy._get_loss_weight(strat, name)
        else:
            w = BaseTrainingStrategy._get_loss_weight(strat, name, iteration=it)
    except TypeError as err:
        assert "needs iteration=" in str(err), err
        return NEEDS_ITERATION
    except ConfigurationError:
        return RAISE
    return NO_WEIGHT if w == 0.0 else NO_WEIGHT + vid(w)


def weight_cases(table: LossWeightTable, losses: Any, names: list[str],
                 scheds: list[dict[str, float]], vid: Vals) -> list[tuple[Row, int]]:  # fmt: skip
    out = []
    for name in names:
        for sched in scheds:
            calls = [("Get", None)] + [
                (c, it) for it in iterations(table.warmup_iterations) for c in ("Get", "Live")
            ]
            for call, it in calls:
                row = weight_row(table, losses, name, call, it, sched, vid)
                out.append((row, observe_weight(table, name, call, it, sched, vid)))
    return out


def stage_row(losses: Any, table: LossWeightTable) -> Row:
    terms = tuple((is_active(s), s.warmup_gated) for s in table.values())
    return ("r", authored(losses), table.warmup_iterations, terms)


def observe_stage(losses: Any, table: LossWeightTable) -> int:
    try:
        pipeline_strategy._refuse_default_gated_stage_loss(
            "s", SimpleNamespace(losses=losses), table
        )
    except ConfigurationError:
        return REFUSE
    return ADMIT


def vae_row(losses: Any, table: LossWeightTable) -> Row | None:
    """The VAE refusal's own term list: the live l1/l2 (None when empty: another refusal)."""
    live = [n for n in ("l1", "l2") if n in table and is_active(table[n])]
    if not live:
        return None
    terms = tuple((True, table[n].warmup_gated) for n in live)
    return ("r", authored(losses), table.warmup_iterations, terms)


def observe_vae(losses: Any) -> int:
    try:
        unified_vae._refuse_undeclared_reconstruction(SimpleNamespace(losses=losses))
    except ConfigurationError as err:
        assert "default warm-up set" in str(err), err
        return REFUSE
    return ADMIT


def synthetic_losses(rng: random.Random, pool: list[str]) -> LossConfigSchema:
    drawn = (rng.choice(pool) for _ in range(rng.randint(1, 4)))
    names = list({canonical_loss_name(n): n for n in drawn}.values())
    recon: dict[str, Any] = {}
    if rng.random() < 0.5:
        recon["warmup_iterations"] = rng.choice((0, 1, 7, 1000))
    if rng.random() < 0.4:
        recon["warmup_losses"] = rng.sample(names, rng.randint(0, len(names)))
    return LossConfigSchema.model_validate(
        {
            "policy": {"output_domain": "image"},
            "image_losses": [
                {"name": n, "weight": rng.choice(WEIGHTS), "enabled": rng.random() < 0.85}
                for n in names
            ],
            "reconstruction": recon,
        }
    )


def _val(v: int | None) -> str:
    return "M.NoWeight{}" if not v else f"M.Weighs{{{v}}}"


def _b(x: bool) -> str:
    return "True{}" if x else "False{}"


def bend_call(row: Row) -> str:
    if row[0] == "r":
        _, a, wi, terms = row
        ts = ", ".join(f"M.Term{{{_b(lv)}, {_b(g)}}}" for lv, g in terms)
        return f"verdict(M.refusal({_b(a)}, {wi}, [{ts}]))"
    _, call, it, wi, d, has, s, (kind, en, v) = row
    c = f"M.Live{{{it}}}" if call == "Live" else (
        "M.Get{M.NoIter{}}" if it is None else f"M.Get{{M.At{{{it}}}}}")  # fmt: skip
    l_ = "M.DefaultSet{}" if has is None else f"M.Written{{{_b(has)}}}"
    sc = "M.Unscheduled{}" if s is None else f"M.Scheduled{{{_val(s)}}}"
    e = {"Declared": f"M.Declared{{{_b(bool(en))}, {_val(v)}}}",
         "SchemaDefault": f"M.SchemaDefault{{{_val(v)}}}", "Nowhere": "M.Nowhere{}"}[kind]  # fmt: skip
    return f"out(M.weight({c}, {wi}, {_b(d)}, {l_}, {sc}, {e}))"


CASES_HEAD = """import Base
import ./model.bend as M

def out(o: M.Out) -> U32:
  match o:
    case M.NeedsIteration{}:
      0
    case M.Raise{}:
      1
    case M.Applied{w}:
      match w:
        case M.NoWeight{}:
          2
        case M.Weighs{v}:
          U32.add(v, 2)

def verdict(v: M.Verdict) -> U32:
  match v:
    case M.Admit{}:
      0
    case M.Refuse{}:
      1

def main() -> List<U32>:
  ["""


def bend_cases(rows: list[Row]) -> str:
    return CASES_HEAD + ", ".join(bend_call(r) for r in rows) + "]\n"
