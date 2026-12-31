"""Validation of a scan policy: the policy and each baseline on the same patients, at the same time
budget. ``best_single``'s row is chosen on training patients, never on the scored ones."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch

from spectramr.core.seeding import generator_from_seed
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.scan_design import Plan, fisher_design, random_plan
from spectramr.infrastructure.training.scan_environment import Patient
from spectramr.infrastructure.training.scan_menu import agent_seed

from .multi_param_terms import log_maps, require
from .scan_agent_baselines import SCAN_BASELINES
from .scan_agent_episodes import EpisodeTrace, report_recorded, report_simulated
from .scan_agent_state import MAPS, rank_writes

__all__ = ["best_single", "evaluate", "planned", "score_batch"]

logger = logging.getLogger(__name__)


def _generator(objective: Any) -> torch.Generator:
    """The same draws at every validation pass."""
    return generator_from_seed(agent_seed(objective.plan, "action", "score", 0))


def _training_patients(objective: Any) -> list[Patient]:
    classes = objective.env.menu.config.patients
    return [
        ("train", classes[k % len(classes)], k // len(classes))
        for k in range(objective.agent.selection_patients)
    ]


def _best_of_random(objective: Any, preset: str, patients: list[Patient]) -> tuple[Plan, float]:
    """The random plan with the lowest mean error on training patients."""
    draws = generator_from_seed(agent_seed(objective.plan, "action", "plans", 0))
    found: list[tuple[float, Plan]] = []
    for _ in range(objective.agent.plan_candidates):
        plan = random_plan(objective.env, preset, draws)
        roll = objective.rollout(
            patients, [preset] * len(patients), _generator(objective),
            SCAN_BASELINES["best_plan"], plans={preset: plan},
        )  # fmt: skip
        found.append((float(roll.error.mean()), plan))
    error, plan = min(found)
    return plan, error


#: Plan baseline to ``(objective, preset, training patients) -> (plan, what it was chosen on)``.
_PLANNERS = {
    "best_plan": _best_of_random,
    "fisher_design": lambda objective, preset, patients: fisher_design(
        objective.env,
        preset,
        patients,
        objective.agent.reward.lesion_boost,
        generator_from_seed(agent_seed(objective.plan, "action", "design", 0)),
    ),
}


def planned(objective: Any, name: str, presets: list[str | None]) -> dict[str, Plan]:
    """The plan of each scanner the baseline ``name`` plays; computed once on training patients
    and written to ``scan_agent/plans_<name>.json``; a further rank, whose patients may need other
    scanners, writes ``plans_<name>_rank<r>.json``."""
    menu = objective.env.menu
    plans = objective.plans.setdefault(name, {})
    wanted = [menu.presets[0]] if menu.choose else [p or menu.default_preset for p in presets]
    for preset in sorted(set(wanted) - set(plans)):
        plan, value = _PLANNERS[name](objective, preset, _training_patients(objective))
        plans[preset] = plan
        logger.info("[scan_agent] %s on %s: %d scans, %.4f", name, preset, len(plan), value)
        if not rank_writes(objective.strategy.config):  # rank 0 planned the same patients
            continue
        out = Path(objective.strategy.config.training.output_dir) / "scan_agent"
        out.mkdir(parents=True, exist_ok=True)
        record = {p: plans[p] for p in sorted(plans)}
        whose = "" if (rank := RankUtility.get_rank()) == 0 else f"_rank{rank}"
        (out / f"plans_{name}{whose}.json").write_text(json.dumps(record))
    return plans


def best_single(objective: Any) -> int:
    """The menu row whose repetition ends with the lowest error on training patients."""
    if objective.single is None:
        env, agent = objective.env, objective.agent
        patients = _training_patients(objective)
        preset = None if agent.scanners is None else agent.scanners[0]
        errors = [
            objective.rollout(
                patients, [preset] * len(patients), _generator(objective),
                SCAN_BASELINES["best_single"], single=row,
            ).error.mean()
            for row in range(len(env.menu.names))
        ]  # fmt: skip
        objective.single = int(torch.stack(errors).argmin())
        logger.info("[scan_agent] best single row: %s", env.menu.names[objective.single])
    return objective.single


def evaluate(
    objective: Any, patients: list[Patient], presets: list[str | None], trace: Any = None
) -> dict[str, dict]:
    """Per policy and patient: ``error``, ``uncertainty``, ``Rollout.found``; for
    ``policy`` also the ``rollout`` they were read from, whose scans ``trace`` records."""
    objective.stamp()
    out = {}
    for name in ("policy", *objective.agent.baselines):
        single = best_single(objective) if name == "best_single" else -1
        plans = planned(objective, name, presets) if name in _PLANNERS else None
        roll = objective.rollout(
            patients, presets, _generator(objective), SCAN_BASELINES.get(name),
            single=single, plans=plans, on_scan=trace if name == "policy" else None,
        )  # fmt: skip
        out[name] = {"error": roll.error, "uncertainty": roll.uncertainty, **roll.found}
        if name == "policy":
            out[name]["rollout"] = roll
    return out


def _feed_probe(objective: Any, roll: Any, batch: Any, batch_index: int | None) -> None:
    """The condition controller's score of a cell: the policy's maps against those after the
    localiser alone, both against the truth."""
    if (probe := getattr(objective.strategy, "_condition_probe", None)) is None:
        return
    truth = objective.env.truth(roll.episode, roll.observation["scale"])
    names = [n for n in objective.cfg.parameters if n in MAPS]
    mask = truth["map_mask"]
    probe.observe(
        prediction=log_maps(roll.maps, names, mask),
        input_batch=log_maps(roll.first_maps, names, mask),
        target=log_maps(truth, names, mask),
        batch_data=batch,
        batch_index=batch_index,
        maps={
            name: {
                "prediction": require(roll.maps, name),
                "input_batch": require(roll.first_maps, name),
                "target": require(truth, name),
            }
            for name in names
        },
    )


def score_batch(
    objective: Any, batch: Any, batch_index: int | None = None
) -> dict[str, torch.Tensor]:
    """``val_agent_<policy>_error``, ``_uncertainty``, ``_seconds``, ``_scans``, ``_share_<row>``, what the
    arm's further terms report (``_change_error``, ``_kspace_error``, ``_fault_error``, ``_redos``)
    and ``val_agent_win_<baseline>`` (baseline error minus the policy's)."""
    patients, presets = objective.patients_of(batch)
    episodes = objective.agent.episodes
    trace = None if episodes is None else EpisodeTrace(objective)
    found = evaluate(objective, patients, presets, trace)
    if episodes is not None:
        report_simulated(objective, patients, presets, _generator, trace)
        if episodes.real is not None and not batch_index:  # once a pass
            report_recorded(objective, _generator)
    _feed_probe(objective, found["policy"]["rollout"], batch, batch_index)
    out: dict[str, torch.Tensor] = {}
    for name, row in found.items():
        for key in sorted(set(row) - {"takes", "rollout"}):
            out[f"val_agent_{name}_{key}"] = row[key].mean()
        takes = row["takes"]
        out[f"val_agent_{name}_scans"] = takes.sum(1).mean()
        shares = takes.sum(0) / takes.sum().clamp_min(1.0)
        for row_name, share in zip(objective.env.choices, shares.unbind(), strict=True):
            out[f"val_agent_{name}_share_{row_name}"] = share
    for name in objective.agent.baselines:
        out[f"val_agent_win_{name}"] = (found[name]["error"] - found["policy"]["error"]).mean()
    out["val_loss"] = out["val_agent_policy_error"]
    return out
