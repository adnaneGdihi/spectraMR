"""Per-artifact flatteners that turn one run file into long-format metric rows.

Split out of :mod:`spectramr.infrastructure.reporting.aggregator`, which discovers the
artifacts and concatenates these frames.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from spectramr.core.seeding import SEED_STAMP_COLUMNS

logger = logging.getLogger(__name__)


def name_training_total(df: pd.DataFrame) -> pd.DataFrame:
    """Reports call the training total ``loss``; the run logs it as ``g_total_loss``."""
    if "g_total_loss" not in df.columns:
        return df
    total = df["g_total_loss"]
    loss = df["loss"].fillna(total) if "loss" in df.columns else total
    return df.drop(columns="g_total_loss").assign(loss=loss)


def _melt_metrics_csv(csv_path: Path | None, split: str, run_id: str, method: str) -> pd.DataFrame:
    """Read a wide metrics CSV and melt to long form."""
    if not csv_path or not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    if df.empty:
        return df
    if split == "train":
        df = name_training_total(df)
    id_vars = [c for c in ("epoch", "step", "iteration") if c in df.columns]
    value_vars = [c for c in df.columns if c not in id_vars and c not in SEED_STAMP_COLUMNS]
    melted = df.melt(id_vars=id_vars, value_vars=value_vars, var_name="metric", value_name="value")
    melted["split"] = split
    melted["run_id"] = run_id
    melted["method"] = method
    # Normalise epoch/step columns into a single 'step' (use first non-null id_var)
    if "step" not in melted.columns and "iteration" in melted.columns:
        melted["step"] = melted["iteration"]
    if "step" not in melted.columns and "epoch" in melted.columns:
        melted["step"] = melted["epoch"]
    # Drop metrics that are entirely empty (e.g. the val_loss / val_total_loss /
    # val_recon_loss headers pre-seeded into the training CSV but never written)
    # so they never surface as phantom all-NaN series in the learning-curve figure.
    if not melted.empty:
        melted = melted[melted.groupby("metric")["value"].transform("count") > 0]
    return melted


def _flatten_eval_json(eval_path: Path | None, run_id: str, method: str) -> pd.DataFrame:
    """Flatten a final-evaluation JSON into long-form rows.

    Supports two shapes:
      1. ``{metric: scalar, ...}`` — one row per metric.
      2. ``{metric: {subject_id: scalar, ...}, ...}`` — one row per (metric, subject).
    """
    if not eval_path or not eval_path.exists():
        return pd.DataFrame()
    with eval_path.open() as f:
        payload: Any = json.load(f)
    rows: list[dict] = []
    for metric, value in payload.items():
        if isinstance(value, dict):
            for subject_id, scalar in value.items():
                rows.append(
                    {
                        "run_id": run_id,
                        "method": method,
                        "metric": metric,
                        "subject_id": subject_id,
                        "value": float(scalar) if scalar is not None else None,
                        "split": "test",
                        "step": -1,
                    }
                )
        else:
            rows.append(
                {
                    "run_id": run_id,
                    "method": method,
                    "metric": metric,
                    "value": float(value) if value is not None else None,
                    "split": "test",
                    "step": -1,
                }
            )
    return pd.DataFrame(rows)


def _flatten_final_metrics(path: Path | None, run_id: str, method: str) -> pd.DataFrame:
    """Flatten a ``final_metrics.json`` (per-arm campaign contract, schema v1).

    ``best.{metric}_best`` entries become ``(metric, split="best", step=-1)``
    rows (the ``_best`` suffix is stripped — the split already encodes it);
    ``final_loss`` / ``early_stopping_best_value`` become ``split="final"`` rows.
    """
    if not path or not path.exists():
        return pd.DataFrame()
    try:
        with path.open() as f:
            payload: Any = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("final_metrics.json unreadable at %s: %s", path, exc)
        return pd.DataFrame()
    rows: list[dict] = []

    def _row(metric: str, value: Any, split: str) -> None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            rows.append(
                {
                    "run_id": run_id,
                    "method": method,
                    "metric": metric,
                    "value": float(value),
                    "split": split,
                    "step": -1,
                }
            )

    for key, value in (payload.get("best") or {}).items():
        _row(key.removesuffix("_best"), value, "best")
    for key in ("final_loss", "early_stopping_best_value", "early_stopping_best_iteration"):
        _row(key, payload.get(key), "final")
    return pd.DataFrame(rows)


# run_summary.json keys folded into the tidy frame, as
# ``source_key: (metric_name, scale)``. ``params_m`` feeds the headline-Pareto
# cost axis; the rest feed the computational profile + run-summary card.
_RUN_SUMMARY_FACTS: dict[str, tuple[str, float]] = {
    "model_params": ("params_m", 1e-6),
    "iterations_per_sec": ("iterations_per_sec", 1.0),
    "duration_sec": ("duration_min", 1.0 / 60.0),
    "effective_batch": ("effective_batch", 1.0),
}


def _flatten_run_summary(path: Path | None, run_id: str, method: str) -> pd.DataFrame:
    """Flatten run-level facts from ``run_summary.json`` into ``split="run"`` rows."""
    if not path or not path.exists():
        return pd.DataFrame()
    try:
        with path.open() as f:
            payload: Any = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("run_summary.json unreadable at %s: %s", path, exc)
        return pd.DataFrame()
    rows: list[dict] = []
    for key, (metric, scale) in _RUN_SUMMARY_FACTS.items():
        value = payload.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            rows.append(
                {
                    "run_id": run_id,
                    "method": method,
                    "metric": metric,
                    "value": float(value) * scale,
                    "split": "run",
                    "step": -1,
                }
            )
    return pd.DataFrame(rows)
