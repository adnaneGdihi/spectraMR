"""What a run folder holds for its page: figures, validation images, snapshots and summaries.

Only file names are listed; images are linked in place, never copied or downscaled, so the
run tree is not written. Paths are relative to the hub root.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import pandas as pd

from spectramr.infrastructure.reporting.dashboard.figure_index import caption, family

from .discover import read_json
from .embedding_assets import embeddings
from .harvest import relpath

logger = logging.getLogger(__name__)

_STEP = re.compile(r"step_?(\d+)")
_FINAL_KEYS = (
    "best",
    "final_loss",
    "early_stopping_best_value",
    "early_stopping_best_iteration",
    "diverged_at_iteration",
    "best_checkpoint_error",
)


def _rel(p: Path, hub: Path) -> str:
    return relpath(p, hub)


def figures(run: Path, hub: Path) -> list[dict]:
    """The plotter figures in ``report/figures``: one entry per PNG, with its PDF if written."""
    figdir = run / "report" / "figures"
    if not figdir.is_dir():
        return []
    out = []
    for png in sorted(figdir.glob("*.png")):
        pdf = png.with_suffix(".pdf")
        out.append(
            {
                "id": png.stem,
                "caption": caption(png.stem),
                "family": family(png.stem),
                "png": _rel(png, hub),
                "pdf": _rel(pdf, hub) if pdf.exists() else None,
            }
        )
    return out


def validation_images(run: Path, hub: Path) -> list[dict]:
    """Prediction/target PNG pairs per validation step (``logs/metrics/{fake,real}_images``)."""
    steps: dict[int, dict] = {}
    for kind in ("real", "fake"):
        d = run / "logs" / "metrics" / f"{kind}_images"
        if not d.is_dir():
            continue
        for png in sorted(d.glob("*.png")):
            m = _STEP.search(png.name)
            if m:
                entry = steps.setdefault(int(m.group(1)), {"step": int(m.group(1))})
                entry.setdefault(kind, []).append(_rel(png, hub))
    return [steps[k] for k in sorted(steps)]


def snapshots(run: Path, hub: Path) -> list[dict]:
    """Debug snapshot PNGs per phase and step (``snapshots/<run_id>/<phase>/step_N/*.png``)."""
    out = []
    for step_dir in sorted(run.glob("snapshots/*/*/step_*")):
        pngs = sorted(step_dir.glob("*.png"))
        m = _STEP.search(step_dir.name)
        if pngs and m:
            out.append(
                {
                    "phase": step_dir.parent.name,
                    "step": int(m.group(1)),
                    "files": [[p.stem, _rel(p, hub)] for p in pngs],
                }
            )
    return out


_GROUP_COLS = ("grouping", "metric", "group", "n", "mean", "std", "median")


def test_groups(run: Path) -> dict[str, list[list]]:
    """Inference folder -> rows of its ``test/summary_by_group.csv`` (per contrast, situation)."""
    out = {}
    for csv in sorted(run.glob("inference*/test/summary_by_group.csv")):
        try:
            df = pd.read_csv(csv)
        except (OSError, ValueError) as exc:
            logger.warning("unreadable %s (%s)", csv, exc)
            continue
        if not set(_GROUP_COLS) <= set(df.columns):
            continue
        df = df[list(_GROUP_COLS)].assign(metric=df["metric"].str.removeprefix("val_"))
        rows = df.round(6).astype(object).where(df.notna(), None).values.tolist()
        out[csv.parent.parent.name] = rows
    return out


def gradient_norms(run: Path) -> dict | None:
    """Layer x step tables of ``analysis/gradient_logs/gradient_norms.csv`` (written in training)."""
    csv = run / "analysis" / "gradient_logs" / "gradient_norms.csv"
    if not csv.exists():
        return None
    try:
        df = pd.read_csv(csv)
    except (OSError, ValueError) as exc:
        logger.warning("unreadable %s (%s)", csv, exc)
        return None
    if df.empty:
        return None
    # A resumed run appends rows for steps it repeats; the last write is the run that went on.
    df = df.drop_duplicates(["iteration", "layer"], keep="last")
    layers = list(dict.fromkeys(df["layer"]))
    out: dict = {"layers": layers, "iterations": sorted(int(i) for i in df["iteration"].unique())}
    for col in ("update_ratio", "grad_share"):
        wide = df.pivot(index="layer", columns="iteration", values=col).reindex(layers)
        out[col] = wide.round(8).astype(object).where(wide.notna(), None).values.tolist()
    return out


def gradient_conflict(run: Path, top: int = 6) -> dict | None:
    """Per optimizer step: the term-gradient cosine matrix at the latest sampled step,
    and cosine over steps for the ``top`` most conflicting pairs (lowest mean cosine).
    Under more than one rank the cosines are rank 0's alone, so ``world_size`` is kept."""
    csv = run / "analysis" / "gradient_logs" / "gradient_conflict.csv"
    if not csv.exists():
        return None
    try:
        df = pd.read_csv(csv)
    except (OSError, ValueError) as exc:
        logger.warning("unreadable %s (%s)", csv, exc)
        return None
    if df.empty:
        return None
    df = df.drop_duplicates(["iteration", "step_name", "term_i", "term_j"], keep="last")
    out: dict = {}
    for step, d in df.groupby("step_name", sort=False):
        last = d[d["iteration"] == d["iteration"].max()]
        terms = list(dict.fromkeys([*last["term_i"], *last["term_j"]]))
        idx = {t: i for i, t in enumerate(terms)}
        matrix: list[list[float | None]] = [
            [1.0 if i == j else None for j in range(len(terms))] for i in range(len(terms))
        ]
        for r in last.itertuples():
            v = None if pd.isna(r.cos) else round(float(r.cos), 6)
            matrix[idx[r.term_i]][idx[r.term_j]] = matrix[idx[r.term_j]][idx[r.term_i]] = v
        d = d.assign(pair=d["term_i"] + " / " + d["term_j"])
        worst = d.groupby("pair")["cos"].mean().sort_values().index[:top]
        lines = []
        for pair in worst:
            p = d[d["pair"] == pair].sort_values("iteration")
            cos = p["cos"].round(6).astype(object).where(p["cos"].notna(), None).tolist()
            lines.append({"pair": pair, "x": [int(i) for i in p["iteration"]], "cos": cos})
        world = int(d["world_size"].max()) if "world_size" in d else 1
        out[str(step)] = {
            "iteration": int(last["iteration"].iloc[0]),
            "world_size": world,  # > 1: rank 0's batch share (rank-local gradients)
            "terms": terms,
            "matrix": matrix,
            "lines": lines,
        }
    return out


def line_saliency(run: Path) -> dict | None:
    """Per probed test slice of ``test/kspace_line_saliency.csv`` (or an inference folder's):
    the phase-encode line index, whether it was acquired, and its saliency."""
    found = sorted(run.glob("test/kspace_line_saliency.csv"))
    found += sorted(run.glob("inference*/test/kspace_line_saliency.csv"))
    if not found:
        return None
    try:
        df = pd.read_csv(found[0])
    except (OSError, ValueError) as exc:
        logger.warning("unreadable %s (%s)", found[0], exc)
        return None
    if df.empty or not {"case_id", "slice", "line", "acquired", "saliency"} <= set(df.columns):
        return None
    out: dict = {"source": str(found[0].relative_to(run)), "slices": []}
    for (index, case), d in df.groupby(["slice", "case_id"], sort=True):
        d = d.sort_values("line")
        value = d["saliency"].round(8)
        out["slices"].append(
            {
                "slice": int(index),
                "case": str(case),
                "line": [int(v) for v in d["line"]],
                "acquired": [int(v) for v in d["acquired"]],
                "saliency": value.astype(object).where(value.notna(), None).tolist(),
            }
        )
    return out


def tables(run: Path, hub: Path) -> list[list[str]]:
    """The end-of-run report's tables (``report/tables/*``), as ``[name, path]``."""
    d = run / "report" / "tables"
    return (
        [[p.name, _rel(p, hub)] for p in sorted(d.glob("*")) if p.is_file()] if d.is_dir() else []
    )


def _numbers(d: dict) -> dict[str, float]:
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[k] = round(float(v), 6)
    return out


def run_assets(run: Path, hub: Path) -> dict:
    """Everything the run page shows beyond the index record."""
    final = read_json(run / "final_metrics.json")
    links = {
        "qc": run / "report" / "qc_report.html",
        "summary_md": run / "report" / "report_summary.md",
        "config": run / "resolved_config.json",
        "tensorboard": run / "tensorboard",
    }
    return {
        "figures": figures(run, hub),
        "val_images": validation_images(run, hub),
        "snapshots": snapshots(run, hub),
        "final": {k: final[k] for k in _FINAL_KEYS if final.get(k) not in (None, "")},
        "final_eval": _numbers(read_json(run / "final_eval.json")),
        "links": {k: _rel(p, hub) for k, p in links.items() if p.exists()},
        "tables": tables(run, hub),
        "test_groups": test_groups(run),
        "gradients": gradient_norms(run),
        "conflict": gradient_conflict(run),
        "saliency": line_saliency(run),
        "embeddings": embeddings(run),
    }
