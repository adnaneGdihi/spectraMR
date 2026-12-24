"""Turn a study's chosen trial into a training arm: the base arm plus the searched values, nothing else.

The export starts from the **base arm's** dict, not the trial's, so the truncated per-trial budget and
the trial output paths stay out. The result is load-validated and the lineage goes in a comment header:
a new ``metadata`` key would load and advertise a knob nothing reads.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from spectramr.application.hpo.validation import HPOSearchSpaceError
from spectramr.config.schemas.hpo_study import Objective, Select
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.hpo.dotted_override import apply_dotted_override

INPROGRESS = Path("experiments/inprogress")


def _best(trials: Sequence[Any], index: int, direction: str) -> Any:
    pick = max if direction == "maximize" else min
    return pick(trials, key=lambda t: t.values[index])


def pick_trial(
    complete: Sequence[Any],
    front: Sequence[Any],
    objectives: Sequence[Objective],
    select: Select | None,
    trial_number: int | None,
) -> Any:
    """The trial to export; never a guess.

    ``complete`` are the COMPLETE trials, ``front`` the Pareto front of a multi-objective study.
    """
    if not complete:
        raise HPOSearchSpaceError("the study has no COMPLETE trial, so there is nothing to export.")
    if trial_number is not None:
        for t in complete:
            if t.number == trial_number:
                return t
        raise HPOSearchSpaceError(
            f"trial {trial_number} is not a COMPLETE trial of this study; "
            f"complete trials: {sorted(t.number for t in complete)}."
        )
    if len(objectives) == 1:
        return _best(complete, 0, objectives[0].direction)
    if select is None:
        raise HPOSearchSpaceError(
            "this study has several objectives, so no single best trial exists. Add "
            "`select: {metric: <one of the objectives>}` to the study file, or pass `--trial N` "
            f"with a trial from the Pareto front {sorted(t.number for t in front)}."
        )
    names = [o.metric for o in objectives]
    i = names.index(select.metric)
    return _best(front, i, objectives[i].direction)


def export_best_arm(
    base_dict: dict[str, Any],
    params: dict[str, Any],
    dest: Path,
    lineage: Sequence[str],
    under: Path | None = None,
) -> Path:
    """Write ``base_dict`` with ``params`` applied to ``dest``; raises unless the result loads."""
    dest = Path(dest)
    if dest.exists():
        raise HPOSearchSpaceError(f"{dest} already exists; choose a new destination path.")
    if under is not None and under.resolve() not in dest.resolve().parents:
        raise HPOSearchSpaceError(
            f"{dest} is outside {under}/; a new arm starts under experiments/inprogress/ "
            "(rule 11). Choose a destination there."
        )
    cfg = copy.deepcopy(base_dict)
    for path, value in params.items():
        apply_dotted_override(cfg, path, value)
    cfg.setdefault("metadata", {})["name"] = dest.stem
    cfg.setdefault("training", {}).pop("output_dir", None)
    try:
        TrainingSettings.settings_from_dict(cfg)
    except Exception as exc:
        raise HPOSearchSpaceError(
            f"the exported arm does not load ({str(exc).splitlines()[0][:200]}); the searched values "
            "are inconsistent with the base arm, so nothing was written."
        ) from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = "".join(f"# {line}\n" for line in lineage)
    dest.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    return dest
