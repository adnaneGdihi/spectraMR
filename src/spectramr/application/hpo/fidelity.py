"""Fidelity pilot: the rank correlation that licenses a pruner (SPEC-LIFECYCLE-001 H3).

A pilot is a finished single-objective study with ``pruner: none``; ``write_fidelity_pilot`` records,
per reported step, the Spearman correlation between the metric at that step and the final metric.
A study that prunes must name a pilot of the same study whose correlation at its first rung clears
``fidelity.min_spearman``. Host-side, once per run, one small JSON read or write.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from spectramr.application.hpo.study import ResolvedStudy
from spectramr.config.schemas.hpo_study import Fidelity
from spectramr.core.metrics.meta_evaluation.paired_comparison import spearman_rho
from spectramr.infrastructure.hpo.optuna_backend import load_study

#: Pilot trials needed before a rank correlation means anything.
MIN_PILOT_TRIALS = 10


class HPOFidelityError(ValueError):
    """A pruner declared without a fidelity pilot that supports it."""


def _identity_without_pruner(study: ResolvedStudy) -> dict[str, Any]:
    return {
        k: v
        for k, v in json.loads(json.dumps(study.identity(), default=str)).items()
        if k != "pruner"
    }


def refuse_pruner_without_pilot(study: ResolvedStudy, fidelity: Fidelity | None) -> None:
    """Refuse a pruner the fidelity pilot does not support; a study without a pruner takes no ``fidelity``."""
    pruner = study.study.pruner
    if pruner == "none":
        if fidelity is not None:
            raise HPOFidelityError(
                "`fidelity` is only for a study that prunes; the pruner is `none`."
            )
        return
    if fidelity is None:
        raise HPOFidelityError(
            f"pruner {pruner!r} needs a `fidelity` block naming a fidelity pilot "
            "(`spectramr hpo S.hpo.yaml --write-pilot DEST` on a `pruner: none` run of the same study)."
        )
    path = Path(fidelity.pilot_report)
    if not path.is_file():
        raise HPOFidelityError(f"fidelity pilot report {path} does not exist; write it first.")
    report = json.loads(path.read_text())
    if report.get("identity") != _identity_without_pruner(study):
        raise HPOFidelityError(
            f"fidelity pilot {path} is from a different study (identity differs); rerun the pilot."
        )
    if report.get("n_complete", 0) < MIN_PILOT_TRIALS:
        raise HPOFidelityError(
            f"fidelity pilot {path} has {report.get('n_complete')} complete trials; "
            f"at least {MIN_PILOT_TRIALS} are needed."
        )
    rungs = sorted(int(k) for k in report["rho_by_step"] if int(k) <= fidelity.min_resource)
    if not rungs:
        raise HPOFidelityError(
            f"fidelity pilot {path} logged no step at or before the first rung {fidelity.min_resource}."
        )
    rho = float(report["rho_by_step"][str(rungs[-1])])
    if math.isnan(rho) or rho < fidelity.min_spearman:
        raise HPOFidelityError(
            f"rank correlation {rho} at step {rungs[-1]} is below min_spearman "
            f"{fidelity.min_spearman} (or nan): early values do not predict the final one, "
            "so pruning on them would discard good trials."
        )


def write_fidelity_pilot(study: ResolvedStudy, out: Path) -> Path:
    """Write ``fidelity_pilot.json`` from a finished pilot study and return its path."""
    if study.study.pruner != "none" or len(study.study.objective) != 1:
        raise HPOFidelityError(
            "a fidelity pilot comes from a single-objective study with `pruner: none` "
            "(a pruned trial has no final value to correlate with)."
        )
    trials = [t for t in load_study(study.name, study.storage).trials if t.state.name == "COMPLETE"]
    steps = sorted({s for t in trials for s in t.intermediate_values})
    rho: dict[str, float] = {}
    for step in steps:
        xs = [
            (t.intermediate_values[step], t.value) for t in trials if step in t.intermediate_values
        ]
        rho[str(step)] = spearman_rho([x for x, _ in xs], [y for _, y in xs])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "identity": _identity_without_pruner(study),
                "n_complete": len(trials),
                "rho_by_step": rho,
            },
            indent=2,
        )
    )
    return out
