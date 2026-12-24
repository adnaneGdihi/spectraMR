"""Long-frame rows from ``sampler_sweep.json``: ``psnr_vs_nfe`` / ``psnr_vs_cfg`` by grid value.

``step`` carries the grid value (the plotters' abscissa) and ``split`` is ``sweep``, so no
comparison phase (``val`` / ``train`` / ``test``) ever lists a sweep curve. Run,
checkpoint and seed come from the file's stamped provenance, never from a directory name.
Each point contributes its headline PSNR only (the plain column, else the cascade mean),
so a cascading arm's per-acceleration columns never mix into one curve.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .metric_names import parse_metric_name

logger = logging.getLogger(__name__)

#: The report metric each sweep axis feeds.
SWEEP_METRICS: dict[str, str] = {"nfe": "psnr_vs_nfe", "cfg": "psnr_vs_cfg"}
SWEEP_SPLIT = "sweep"


def headline_psnr(metrics: dict[str, Any]) -> float | None:
    """The point's headline PSNR: the plain ``psnr`` column, else its cascade ``_mean``."""
    found: dict[str | None, float] = {}
    for name, value in metrics.items():
        parsed = parse_metric_name(name)
        if parsed.base == "psnr" and parsed.is_headline and isinstance(value, (int, float)):
            found[parsed.aggregate] = float(value)
    return found.get(None, found.get("_mean"))


def sweep_rows(path: Path | None, run_id: str, method: str) -> pd.DataFrame:
    """One row per grid point of the sweep file at ``path``; empty when there is none."""
    if path is None or not path.is_file():
        return pd.DataFrame()
    try:
        payload: Any = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("sampler_sweep.json unreadable at %s: %s", path, exc)
        return pd.DataFrame()
    prov = payload.get("provenance") or {}
    if payload.get("status") == "failed":
        logger.warning("sampler_sweep.json at %s is partial: %s", path, payload.get("failure"))
    metric = SWEEP_METRICS.get(prov.get("axis"))
    if metric is None:
        logger.warning("sampler_sweep.json at %s names no known axis: %r", path, prov.get("axis"))
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for point in payload.get("points") or []:
        psnr = headline_psnr(point.get("metrics") or {})
        if psnr is None:
            logger.warning(
                "sampler_sweep.json at %s: point %s=%s scored no headline psnr; left out",
                path,
                prov.get("axis"),
                point.get("value"),
            )
            continue
        rows.append(
            {
                "run_id": run_id,
                "method": method,
                "metric": metric,
                "step": float(point["value"]),
                "value": psnr,
                "split": SWEEP_SPLIT,
                "seed": prov.get("seed"),
                "weights": prov.get("weights"),
                "weights_iteration": prov.get("weights_iteration"),
                "n_cases": point.get("n_cases"),
            }
        )
    return pd.DataFrame(rows)


__all__ = ["SWEEP_METRICS", "SWEEP_SPLIT", "headline_psnr", "sweep_rows"]
