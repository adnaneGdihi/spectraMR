"""Planted Python mutants for the warm-up gate differential: (target, attribute, replacement).

Each is one route of ``contribute/warmup_gate`` broken in the live code; the differential
must disagree with the proven model on at least one case under every one of them.
"""

from __future__ import annotations

from typing import Any

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies import base, pipeline_strategy
from spectramr.infrastructure.training.strategies.base_support import loss_weights
from spectramr.infrastructure.training.strategies.loss_folding import scheduled_overrides
from spectramr.models.losses.computers import unified_vae
from spectramr.models.losses.weights import (
    LEGACY_WARMUP_LOSSES,
    LossWeightTable,
    _schema_defaults,
    canonical_loss_name,
    resolve_loss_weight,
)


def _default_iteration(self: Any, loss_name: str, epoch: int = 0, **kwargs: Any) -> float:
    """The reader as it stood before B0-4: an omitted iteration resolves at 0."""
    return resolve_loss_weight(
        self._weight_table,
        loss_name,
        scheduled=scheduled_overrides(self),
        iteration=kwargs.get("iteration", 0),
    )


def _off_by_one(self: LossWeightTable, canonical: str, iteration: int) -> bool:
    return iteration <= self.warmup_iterations and canonical in self.warmup_losses


def _gate_ignores_set(self: LossWeightTable, canonical: str, iteration: int) -> bool:
    return iteration < self.warmup_iterations


def _refuse(live: list[str], table: Any) -> None:
    if table.warmup_iterations > 0 and live and all(table[n].warmup_gated for n in live):
        raise ConfigurationError("default warm-up set")


def _stage_ignores_declared(stage: str, config: Any, table: Any) -> None:
    _refuse(sorted(n for n, s in table.items() if s.enabled and s.weight > 0), table)


def _stage_fires_on_any(stage: str, config: Any, table: Any) -> None:
    live = [n for n, s in table.items() if s.enabled and s.weight > 0]
    if table.warmup_iterations > 0 and any(table[n].warmup_gated for n in live):
        raise ConfigurationError("default warm-up set")


def _vae_ignores_declared(config: Any, table: Any, live: list[str]) -> None:
    _refuse(live, table)


def _undeclared_at_one(table: Any, name: str, **kwargs: Any) -> float:
    """The historical defect: a name declared nowhere weighs 1.0."""
    try:
        return resolve_loss_weight(table, name, **kwargs)
    except ConfigurationError:
        return 1.0


def _disabled_applied(table: Any, name: str, **kwargs: Any) -> float:
    spec = table.get(canonical_loss_name(name))
    if spec is not None and not spec.enabled and not kwargs.get("scheduled"):
        return 0.5
    return resolve_loss_weight(table, name, **kwargs)


def _live_undeclared_weighs_zero(self: Any, loss_name: str) -> float:
    """The live reader as it stood before 2026-11-22: an undeclared name weighs 0.0."""
    return resolve_loss_weight(
        self._weight_table,
        loss_name,
        scheduled=scheduled_overrides(self),
        iteration=resolve_loop_iteration(self),
        declared_only=True,
    )


def _schema_counts_as_written(self: Any, loss_name: str) -> bool:
    """The guard as it stood before the owner rule of 2026-11-22: a schema default declares."""
    canonical = canonical_loss_name(loss_name)
    return canonical in self._weight_table or canonical in _schema_defaults()


def _live_schema_default_weighs_zero(self: Any, loss_name: str) -> float:
    """The live reader as it stood before 2026-11-22: a schema-default-only term weighs 0.0."""
    if not _schema_counts_as_written(self, loss_name):
        raise ConfigurationError("declared nowhere")
    return resolve_loss_weight(
        self._weight_table,
        loss_name,
        scheduled=scheduled_overrides(self),
        iteration=resolve_loop_iteration(self),
        declared_only=True,
    )


def _written_list_ignored(self: LossWeightTable, canonical: str, iteration: int) -> bool:
    return iteration < self.warmup_iterations and canonical in LEGACY_WARMUP_LOSSES


def _stage_ignores_closed_window(stage: str, config: Any, table: Any) -> None:
    recon = getattr(getattr(config, "losses", None), "reconstruction", None)
    if {"warmup_losses", "warmup_iterations"} & set(getattr(recon, "model_fields_set", ())):
        return
    live = [n for n, s in table.items() if s.enabled and s.weight > 0]
    if live and all(table[n].warmup_gated for n in live):
        raise ConfigurationError("default warm-up set")


MUTANTS: dict[str, tuple[Any, str, Any]] = {
    "default_iteration_restored": (base.BaseTrainingStrategy, "_get_loss_weight", _default_iteration),
    "gate_off_by_one": (LossWeightTable, "warmup_holds", _off_by_one),
    "gate_ignores_the_set": (LossWeightTable, "warmup_holds", _gate_ignores_set),
    "schedule_ignored": (loss_weights, "scheduled_overrides", lambda obj: {}),
    "live_reads_iteration_zero": (loss_weights, "resolve_loop_iteration", lambda obj: 0),
    "stage_refusal_ignores_declared": (
        pipeline_strategy, "_refuse_default_gated_stage_loss", _stage_ignores_declared),
    "stage_refusal_fires_on_any_gated": (
        pipeline_strategy, "_refuse_default_gated_stage_loss", _stage_fires_on_any),
    "undeclared_weighs_one": (loss_weights, "resolve_loss_weight", _undeclared_at_one),
    "disabled_applied": (loss_weights, "resolve_loss_weight", _disabled_applied),
    "live_undeclared_weighs_zero": (
        base.BaseTrainingStrategy, "_live_loss_weight", _live_undeclared_weighs_zero),
    "written_list_ignored": (LossWeightTable, "warmup_holds", _written_list_ignored),
    "live_takes_the_schema_default": (
        base.BaseTrainingStrategy, "_live_weight_is_declared", _schema_counts_as_written),
    "live_schema_default_weighs_zero": (
        base.BaseTrainingStrategy, "_live_loss_weight", _live_schema_default_weighs_zero),
    "stage_refusal_ignores_closed_window": (
        pipeline_strategy, "_refuse_default_gated_stage_loss", _stage_ignores_closed_window),
    "vae_refusal_ignores_declared": (
        unified_vae, "_refuse_default_gated_reconstruction", _vae_ignores_declared),
}  # fmt: skip


LAW_SET = "contribute/warmup_gate"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "gate_off_by_one": (
        "gate_lifts_at_warmup_end",
        "Bool.and(g, U32.is_lt(n, wi))",
        "Bool.and(g, U32.is_le(n, wi))",
    ),
    "gate_never_holds": (
        "gate_holds_until_warmup_end",
        "    case True{}:\n      NoWeight{}\n    case False{}:\n      w",
        "    case True{}:\n      w\n    case False{}:\n      w",
    ),
    "gate_ignores_the_set": (
        "undeclared_warmup_gates_only_the_default_set",
        "Bool.and(g, U32.is_lt(n, wi))",
        "Bool.and(True{}, U32.is_lt(n, wi))",
    ),
    "written_list_ignored": (
        "written_list_replaces_the_default_set",
        "    case Written{+h}:\n      h",
        "    case Written{+h}:\n      d",
    ),
    "default_iteration_restored": (
        "iteration_is_required",
        "        case NoIter{}:\n          NeedsIteration{}",
        "        case NoIter{}:\n          resolve(s, e, holds(gated(d, l), 0, wi), False{})",
    ),
    "get_ignores_the_iteration": (
        "gate_holds_until_warmup_end",
        "resolve(s, e, holds(gated(d, l), n, wi), False{})",
        "resolve(s, e, holds(gated(d, l), 0, wi), False{})",
    ),
    "live_ignores_the_iteration": (
        "live_reader_holds_until_warmup_end",
        "resolve(s, e, holds(gated(d, l), n, wi), True{})",
        "resolve(s, e, holds(gated(d, l), 0, wi), True{})",
    ),
    "schedule_ignored": (
        "schedule_supersedes_the_gate",
        "    case Scheduled{+w}:\n      Applied{w}",
        "    case Scheduled{+w}:\n      from_table(e, h, only)",
    ),
    "disabled_applied": (
        "disabled_weighs_nothing",
        "        case False{}:\n          Applied{NoWeight{}}\n    case SchemaDefault",
        "        case False{}:\n          Applied{w}\n    case SchemaDefault",
    ),
    "undeclared_falls_to_a_default": (
        "undeclared_name_is_refused",
        "        case False{}:\n          Raise{}",
        "        case False{}:\n          Applied{Weighs{1}}",
    ),
    "schema_default_skips_the_gate": (
        "schema_default_is_held",
        "        case False{}:\n          Applied{unless(h, w)}\n    case Nowhere",
        "        case False{}:\n          Applied{w}\n    case Nowhere",
    ),
    "live_undeclared_weighs_zero": (
        "live_reader_refuses_undeclared_name",
        "    case Nowhere{}:\n      match only:\n        case True{}:\n          Raise{}",
        "    case Nowhere{}:\n      match only:\n        case True{}:\n          Applied{NoWeight{}}",
    ),
    "live_schema_default_weighs_zero": (
        "live_reader_refuses_a_schema_default",
        "    case SchemaDefault{+w}:\n      match only:\n        case True{}:\n          Raise{}",
        "    case SchemaDefault{+w}:\n      match only:\n        case True{}:\n          Applied{NoWeight{}}",
    ),
    "refusal_ignores_the_authored_warmup": (
        "every_other_objective_is_admitted",
        "    case True{}:\n      Admit{}",
        "    case True{}:\n      when(Bool.and(U32.is_lt(0, wi), Bool.and(any_live(ts), live_all_gated(ts))))",
    ),
    "refusal_ignores_a_closed_window": (
        "every_other_objective_is_admitted",
        "U32.is_lt(0, wi)",
        "True{}",
    ),
    "refusal_fires_on_any_gated_term": (
        "every_other_objective_is_admitted",
        "Bool.and(g, live_all_gated(t))",
        "Bool.or(g, live_all_gated(t))",
    ),
    "refusal_counts_dead_terms": (
        "every_other_objective_is_admitted",
        "Bool.or(lv, any_live(t))",
        "Bool.or(True{}, any_live(t))",
    ),
    "refusal_fires_on_no_live_term": (
        "every_other_objective_is_admitted",
        "Bool.and(any_live(ts), live_all_gated(ts))",
        "live_all_gated(ts)",
    ),
    "refusal_never_fires": (
        "only_default_gated_terms_are_refused",
        "      Refuse{}\n    case False{}:\n      Admit{}",
        "      Admit{}\n    case False{}:\n      Admit{}",
    ),
}
