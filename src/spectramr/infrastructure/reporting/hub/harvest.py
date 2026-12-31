"""Harvest a run, a campaign or a tree of campaigns into the compact records the hub draws.

Reads only what runs wrote (``run_summary.json``, ``resolved_config.json``, the train/val
CSVs, every ``inference*/test_metrics.json`` and its per-slice CSV); nothing is recomputed.
A run is identified by its ``run_id``: the nested ``campaigns/campaigns/`` mirror repeats
runs, and for each inference folder the copy that finished last wins.
"""

from __future__ import annotations

import logging
import math
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from spectramr.core.seeding import SEED_STAMP_COLUMNS

from ..aggregator_flatten import name_training_total

from .discover import campaign_kind, campaigns, read_json, stale_state_rows
from .metric_specs import metric_specs
from .records import PassRecord, RunRecord

logger = logging.getLogger(__name__)

MAX_TRAIN_POINTS = 400
_COUNTERS = re.compile(r"(batches_failed|batches_attempted|samples_skipped|monitor_coverage)")


def finite(v: object) -> float | None:
    """``v`` to seven significant digits, or None when it is not a finite number."""
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return float(f"{f:.7g}") if math.isfinite(f) else None


def _strip(name: str) -> str:
    return name[4:] if name.startswith("val_") else name


def _acquisition(cfg: dict) -> tuple[float | None, str | None]:
    """R and sampling pattern from the declared masking transform, never from the arm name."""
    for t in (cfg.get("data", {}).get("processing", {}) or {}).get("transforms") or []:
        kw = (t or {}).get("kwargs") or {}
        if "acceleration" in kw:
            return finite(kw["acceleration"]), kw.get("pattern")
    cs = (cfg.get("physics", {}) or {}).get("compressed_sensing") or {}
    return finite(cs.get("acceleration_factor")), None


def _frame(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path) if path.exists() else None
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.warning("unreadable %s (%s)", path, exc)
        return None


def _columns(df: pd.DataFrame, x: str, max_points: int | None) -> dict[str, list]:
    if max_points and len(df) > max_points:
        df = df.iloc[:: math.ceil(len(df) / max_points)]
    out = {x: [finite(v) for v in df[x]]}
    for c in df.columns:
        if c in (x, "epoch", *SEED_STAMP_COLUMNS) or _COUNTERS.search(c) or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        vals = [finite(v) for v in df[c]]
        if any(v is not None for v in vals):
            out[_strip(c)] = vals
    return out


def curves(run: Path, max_train_points: int | None = MAX_TRAIN_POINTS) -> dict | None:
    """Train (every ``n``-th row, at most ``max_train_points``) and validation curves."""
    train = _frame(run / "logs" / "training_metrics.csv")
    val = _frame(run / "logs" / "validation_metrics.csv")
    out = {}
    if train is not None and "iteration" in train:
        out["train"] = _columns(name_training_total(train), "iteration", max_train_points)
    if val is not None and "iteration" in val:
        out["val"] = _columns(val, "iteration", None)
    return out or None


def per_slice(inf: Path, page_dir: Path) -> dict | None:
    """Per-slice test metrics joined to the rendered slice PNGs, as columns."""
    df = _frame(inf / "test" / "per_slice_metrics.csv")
    if df is None or df.empty:
        return None
    idx = _frame(inf / "test" / "slices" / "slice_index.csv")
    keys = ["subject_id", "contrast", "file_id", "slice_index"]
    if idx is not None and {*keys, "image"} <= set(idx.columns):
        df = df.drop(columns=["image"], errors="ignore")
        df = df.merge(idx[[*keys, "image"]].drop_duplicates(keys), on=keys, how="left")
        root = inf / "test"
        rel = Path(relpath(root, page_dir))
        df["image"] = [(rel / p).as_posix() if isinstance(p, str) else None for p in df["image"]]
    out: dict[str, list] = {}
    for c in ("subject_id", "contrast", "slice_index", "image"):
        if c in df:
            out[c] = [None if pd.isna(v) else (v if isinstance(v, str) else int(v)) for v in df[c]]
    for c in df.columns:
        if c.startswith("val_") and pd.api.types.is_numeric_dtype(df[c]):
            out[_strip(c)] = [finite(v) for v in df[c]]
    return out


def relpath(target: Path, page_dir: Path) -> str:
    return Path(os.path.relpath(target.resolve(), page_dir.resolve())).as_posix()


def _link(path: Path, page_dir: Path) -> str | None:
    return relpath(path, page_dir) if path.exists() else None


def run_record(run: Path, campaign: str, page_dir: Path) -> RunRecord:
    s = read_json(run / "run_summary.json")
    cfg = read_json(run / "resolved_config.json")
    r, pattern = _acquisition(cfg)
    hw = s.get("hardware") or {}
    git = s.get("git") or {}
    status = "no summary" if not s else ("success" if s.get("success") else "failed")
    return {
        "id": s.get("run_id") or f"{campaign}/{run.name}",
        "campaign": campaign,
        "kind": campaign_kind(campaign),
        "name": run.name,
        "status": status,
        "error_type": s.get("error_type"),
        "error": (s.get("error") or "")[:400] or None,
        "duration_h": finite((s.get("duration_sec") or 0) / 3600) if s else None,
        "started": s.get("started_at"),
        "host": s.get("host"),
        "gpu": ", ".join(hw.get("gpu_types") or {}) or None,
        "sha": git.get("sha_short"),
        "model": s.get("model_type") or cfg.get("model", {}).get("model_type"),
        "strategy": (s.get("strategy_class") or "").rsplit(".", 1)[-1] or None,
        "params": s.get("model_params"),
        "R": r,
        "pattern": pattern,
        "qc": _link(run / "report" / "qc_report.html", page_dir),
        "dir": relpath(run, page_dir),
    }


def _finished(inf: Path) -> str:
    """When this inference pass ended: its run summary, else the test file's mtime (ISO, UTC)."""
    s = read_json(inf / "run_summary.json")
    if s.get("ended_at"):
        return str(datetime.fromisoformat(s["ended_at"]).astimezone(UTC).isoformat())
    mtime = (inf / "test_metrics.json").stat().st_mtime
    return datetime.fromtimestamp(mtime, UTC).isoformat()


def test_record(inf: Path, run_id: str, page_dir: Path) -> PassRecord | None:
    t = read_json(inf / "test_metrics.json")
    if not t.get("metrics"):
        return None
    weights = str(t.get("weights") or "")
    return {
        "run": run_id,
        "variant": inf.name,
        "split": t.get("split"),
        "manifest": Path(str(t.get("manifest") or "")).name or None,
        "n_cases": t.get("n_cases"),
        "weights_iteration": t.get("weights_iteration"),
        "weights": Path(weights).stem if weights else None,
        "metrics": {
            _strip(k): finite(v) for k, v in t["metrics"].items() if finite(v) is not None
        },
        "report": _link(inf / "test" / "report.html", page_dir),
        "ended": _finished(inf),
        "slices_csv": _link(inf / "test" / "per_slice_metrics.csv", page_dir),
    }


def page_name(run_id: str) -> str:
    """The run page path, stable across rebuilds: a filesystem-safe form of the run id."""
    return f"run/{re.sub(r'[^A-Za-z0-9._-]+', '_', run_id)}.html"


def harvest(root: Path, page_dir: Path, sink) -> dict:  # type: ignore[no-untyped-def]
    """Walk ``root``; ``sink(kind, key, payload)`` stores the lazily loaded per-run data."""
    runs: dict[str, RunRecord] = {}
    curve_names: set[str] = set()
    passes: dict[tuple[str, str], list[Path]] = {}
    for campaign, cdir, run_list, primary_dir in campaigns(root):
        names = set()
        for run in run_list:
            names.add(run.name)
            rec = run_record(run, campaign, page_dir)
            if rec["id"] not in runs:
                rec["key"] = f"r{len(runs)}"
                rec["page"] = page_name(rec["id"])
                c = curves(run)
                rec["has_curves"] = c is not None
                if c is not None:
                    sink("curves", rec["key"], c)
                    curve_names.update(*c.values())
                runs[rec["id"]] = rec
            for inf in sorted(run.glob("inference*")):
                if (inf / "test_metrics.json").exists():
                    passes.setdefault((rec["id"], inf.name), []).append(inf)
        if primary_dir:
            for row in stale_state_rows(cdir, campaign, names):
                row["page"] = page_name(row["id"])
                runs.setdefault(row["id"], row)
    tests: dict[tuple[str, str], PassRecord] = {}
    for (run_id, _variant), copies in passes.items():
        # The same pass mirrored twice: the copy re-inferred last carries the current scoring.
        candidates = [t for t in (test_record(inf, run_id, page_dir) for inf in copies) if t]
        if not candidates:
            continue
        i = max(range(len(candidates)), key=lambda j: candidates[j]["ended"])
        t = candidates[i]
        t["copies"] = len(candidates)
        t["key"] = f"t{len(tests)}"
        sl = per_slice(copies[i], page_dir)
        t["has_slices"] = sl is not None
        if sl is not None:
            sink("slices", t["key"], sl)
        tests[(run_id, _variant)] = t
    for t in tests.values():
        t["metrics"] = {k: v for k, v in t["metrics"].items() if not _COUNTERS.search(k)}
    metric_names = sorted({m for t in tests.values() for m in t["metrics"]})
    specs = metric_specs(sorted({*metric_names, *curve_names} - {"iteration"}))
    return {
        "runs": list(runs.values()),
        "tests": list(tests.values()),
        "directions": {m: specs[m]["direction"] for m in metric_names},
        "metrics": specs,
    }
