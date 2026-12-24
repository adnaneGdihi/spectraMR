"""The few-shot learning curve (SPEC-LIFECYCLE-001 F8): mean and spread of a metric per (target, n).

Each run's ``resolved_config.json`` carries ``data.split.few_shot`` and ``train_sites``; ``aggregate``
stamps them onto the metric frame through ``stamp_few_shot_columns`` and the registered table
``tab_few_shot_learning_curve`` reduces them. Cost: host-side, once per report, over the logged rows.
"""

import json
from pathlib import Path

import pandas as pd

from spectramr.core.seeding import SeedPlan

__all__ = [
    "N_COLUMN",
    "SEED_COLUMN",
    "TARGET_COLUMN",
    "learning_curve",
    "make",
    "stamp_few_shot_columns",
]

N_COLUMN, SEED_COLUMN, TARGET_COLUMN = "few_shot_n", "few_shot_seed", "few_shot_target"
_GROUP = [TARGET_COLUMN, N_COLUMN, "split", "metric"]


def _drawn_seed(few: dict, run_dir: Path, config: dict) -> int:
    """The declared seed, else the one ``provenance.json`` stamped, else the SeedPlan re-derivation."""
    if few.get("seed") is not None:
        return int(few["seed"])
    try:
        return int(json.loads((run_dir / "provenance.json").read_text())["data_split"]["few_shot"]["seed"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        plan = SeedPlan(master=int(config["run"]["seed"]), split=int(config["run"]["seeds"]["split"]))
        return plan.few_shot_seed(config["data"]["dataset_type"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{run_dir}: data.split.few_shot.seed is unset, provenance.json carries no "
            "data_split.few_shot.seed and resolved_config.json lacks run.seed, run.seeds.split or "
            "data.dataset_type to re-derive it, so the run's draw seed is unknown"
        ) from exc


def stamp_few_shot_columns(df: pd.DataFrame, run_dir: str | Path) -> pd.DataFrame:
    """Add the three few-shot columns when the run declared ``data.split.few_shot``; else return ``df`` unchanged.

    The target is the run's ``train_sites`` joined by ``+``, ``all`` when it names none.
    """
    try:
        config = json.loads((Path(run_dir) / "resolved_config.json").read_text())
        data = config.get("data") or {}
    except (OSError, ValueError, AttributeError):
        return df
    split = data.get("split") if isinstance(data, dict) else None
    few = (split or {}).get("few_shot")
    if df is None or df.empty or not isinstance(few, dict):
        return df
    sites = split.get("train_sites") or []
    # A run recorded before the 2026-12-01 rename froze the count as `n_subjects`.
    subjects = few["num_subjects"] if "num_subjects" in few else few["n_subjects"]
    return df.assign(
        **{
            N_COLUMN: int(subjects),
            SEED_COLUMN: _drawn_seed(few, Path(run_dir), config),
            TARGET_COLUMN: "+".join(map(str, sites)) or "all",
        }
    )


def learning_curve(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (target, n, split, metric): mean, sample std, min, max and the seed count.

    A run contributes its last logged value (by ``step``); ``std`` is NaN for a single seed.
    """
    need = {N_COLUMN, SEED_COLUMN, TARGET_COLUMN, "split", "metric", "value", "run_id"}
    if missing := need - set(df.columns):
        raise ValueError(
            f"learning curve needs columns {sorted(missing)}; got {sorted(df.columns)}"
        )
    work = df.dropna(subset=["value"])
    if "step" in work.columns:
        work = work.sort_values("step", na_position="first", kind="stable")
    per_run = (
        work.groupby(["run_id", SEED_COLUMN, *_GROUP], dropna=False)["value"].last().reset_index()
    )
    out = (
        per_run.groupby(_GROUP, dropna=False)["value"]
        .agg(mean="mean", std="std", min="min", max="max", n_seeds="count")
        .reset_index()
    )
    return out.sort_values(_GROUP).reset_index(drop=True)


def make(df: pd.DataFrame, out_dir: str | Path, **_ignored: object) -> dict[str, Path] | None:
    """Emit the learning-curve table; ``None`` when no run in ``df`` declared ``few_shot``."""
    if df is None or df.empty or N_COLUMN not in df.columns:
        return None
    from .tables import triple_emit

    return triple_emit(
        learning_curve(df),
        out_dir,
        "few_shot_learning_curve",
        caption="Few-shot learning curve: metric mean and spread over seeds, per target and number of subjects.",
        label="tab:few_shot_learning_curve",
        floatfmt=".4f",
    )
