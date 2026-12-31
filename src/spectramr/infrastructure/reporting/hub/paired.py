"""Every tested arm against its own baseline, paired on the held-out slices both scored.

The statistics are the contrast reports' own (:mod:`..per_subject_stats`): slices are paired
on their identity, averaged within a subject, and tested over subjects. Two arms are compared
only within one inference folder and on one manifest; an arm that cannot be paired is listed
with the reason and never as "no difference".
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from spectramr.core.metrics.reciprocal import is_reciprocal
from spectramr.infrastructure.reporting.comparison.contrast_stats import apply_holm
from spectramr.infrastructure.reporting.per_slice import (
    SLICE_KEY,
    SlicePass,
    canonical_index,
)
from spectramr.infrastructure.reporting.per_subject_stats import compare_subjects, pair_on_slices

from .harvest import finite
from .metric_specs import metric_spec
from .records import ComparisonRow, Outcome, PassRecord, RunRecord, SkippedArm

logger = logging.getLogger(__name__)

ALPHA = 0.05
#: Not a result of the arm: its input's own score, and objectives that differ between arms.
_NOT_COMPARED = {"input", "training"}


def read_test_slices(csv: Path) -> SlicePass:
    """The per-slice test rows of one inference folder, indexed by slice identity.

    Raises:
        ValueError: the rows do not identify one slice each, so they cannot be paired.
    """
    frame = pd.read_csv(csv, dtype=str, keep_default_na=False)
    for key in ("subject_id", "slice_index"):
        if key not in frame or (frame[key].str.strip() == "").any():
            raise ValueError(f"its per-slice rows carry no {key}")
    for key in SLICE_KEY:
        if key not in frame:
            frame[key] = ""
    frame.index = canonical_index(frame)
    repeated = int(frame.index.duplicated().sum())
    if repeated:
        raise ValueError(f"{repeated} of its per-slice rows repeat a slice identity")
    columns = [c for c in frame.columns if c.startswith("val_")]
    return SlicePass(frame[columns], iteration=0, selection="test", replayed=0, files=(str(csv),))


def _compared(passes: tuple[SlicePass, SlicePass]) -> list[str]:
    shared = set(passes[0].metric_columns) & set(passes[1].metric_columns)
    specs = {c: metric_spec(c.removeprefix("val_")) for c in shared}
    return sorted(c for c, s in specs.items() if s.direction and s.family not in _NOT_COMPARED)


def _row(run: str, ref: str, column: str, mine: SlicePass, theirs: SlicePass) -> dict | None:
    """One metric's comparison before Holm correction; None when it has no two shared subjects."""
    try:
        paired = pair_on_slices(mine, theirs, column, column)
    except (KeyError, ValueError) as exc:  # KeyError: a pooled ratio logged without its sums
        logger.warning("%s vs %s on %s: %s", run, ref, column, exc)
        return None
    if paired.n_subjects < 2:
        return None
    tests = compare_subjects(paired)
    metric = column.removeprefix("val_")
    return {
        "run": run,
        "ref": ref,
        "metric": metric,
        "n_subjects": paired.n_subjects,
        "n_slices": paired.n_slices,
        "mean": finite(paired.table["a"].mean()),
        "ref_mean": finite(paired.table["b"].mean()),
        "diff": finite(tests["paired_ttest"]["mean_diff"]),
        "low": finite(tests["bootstrap_ci"]["ci_lower"]),
        "high": finite(tests["bootstrap_ci"]["ci_upper"]),
        "d": finite(tests["effect_size"]["cohens_d"]),
        "p": finite(tests["paired_ttest"]["p_value"]),
        "scale": paired.scale,
        "holm_family": ref,
        "phase": "test",
        "p_ttest": tests["paired_ttest"]["p_value"],
    }


def _outcome(row: Mapping) -> Outcome:
    if row["p_holm"] is None or row["diff"] is None or not row["p_holm"] < ALPHA:
        return "unclear"
    # A reciprocal metric is compared on 1/x, where lower is better whatever x prefers.
    lower = is_reciprocal(row["metric"]) or metric_spec(row["metric"]).direction == "lower"
    return "better" if (row["diff"] < 0) == lower else "worse"


def _correct(rows: list[dict]) -> list[ComparisonRow]:
    """Holm-correct each metric over the arms sharing a baseline, then read the outcome."""
    apply_holm([r for r in rows if finite(r["p_ttest"]) is not None])
    out: list[ComparisonRow] = []
    for r in rows:
        r["p_holm"] = finite(r.get("p_holm"))
        r["outcome"] = _outcome(r)
        out.append({k: r[k] for k in ComparisonRow.__annotations__})  # type: ignore[misc]
    return out


def caveats(run: RunRecord, ref: RunRecord, mine: PassRecord, theirs: PassRecord) -> list[str]:
    """What else differs between two arms besides the setting under test."""
    out = []
    if (run.get("R"), run.get("pattern")) != (ref.get("R"), ref.get("pattern")):
        out.append("sampled differently from its baseline")
    if mine.get("weights_iteration") != theirs.get("weights_iteration"):
        out.append(
            f"tested at step {mine.get('weights_iteration')}, "
            f"baseline at {theirs.get('weights_iteration')}"
        )
    return out


def _compare_folder(
    tested: Mapping[str, PassRecord],
    runs: Mapping[str, RunRecord],
    refs: Mapping[str, str],
    out: Path,
) -> dict:
    slices: dict[str, SlicePass | str] = {}

    def load(rid: str) -> SlicePass | str:
        if rid not in slices:
            csv = tested[rid].get("slices_csv") if rid in tested else None
            try:
                slices[rid] = read_test_slices(out / csv) if csv else "it wrote no per-slice rows"
            except (OSError, ValueError) as exc:
                slices[rid] = str(exc)
        return slices[rid]

    rows: list[dict] = []
    skipped: list[SkippedArm] = []
    notes: dict[str, list[str]] = {}
    for rid, mine in tested.items():
        ref = refs.get(rid)
        if ref is None or ref == rid:
            continue
        a, b = load(rid), load(ref)
        reason = None
        if ref not in tested:
            reason = "its baseline has no test score in this folder"
        elif mine.get("manifest") != tested[ref].get("manifest"):
            reason = "it was tested on a different manifest from its baseline"
        elif isinstance(a, str):
            reason = a
        elif isinstance(b, str):
            reason = f"its baseline cannot be paired: {b}"
        else:
            found = [r for c in _compared((a, b)) if (r := _row(rid, ref, c, a, b))]
            rows += found
            if not found:
                reason = "it shares fewer than two scored subjects with its baseline"
            elif extra := caveats(runs[rid], runs[ref], mine, tested[ref]):
                notes[rid] = extra
        if reason:
            skipped.append({"run": rid, "ref": ref, "reason": reason})
    return {"rows": _correct(rows), "skipped": skipped, "caveats": notes}


def tally(rows: Iterable[ComparisonRow]) -> dict[str, dict[str, int]]:
    """Metric -> how many arms came out better, worse and unclear against their baseline."""
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        counts = out.setdefault(r["metric"], {"better": 0, "worse": 0, "unclear": 0})
        counts[r["outcome"]] += 1
    return out


def compare_campaign(
    runs: Iterable[RunRecord], tests: Iterable[PassRecord], refs: Mapping[str, str], out: Path
) -> dict[str, dict]:
    """Inference folder -> ``{rows, skipped, caveats}`` for one campaign; ``{}`` without baselines.

    ``refs`` is each run's own baseline (:func:`.design.reference`); ``out`` is the hub root the
    records' paths are relative to.
    """
    by_id = {r["id"]: r for r in runs}
    folders: dict[str, dict[str, PassRecord]] = {}
    for t in tests:
        if t["run"] in by_id:
            folders.setdefault(t["variant"], {})[t["run"]] = t
    compared = {v: _compare_folder(ts, by_id, refs, out) for v, ts in folders.items() if refs}
    return {v: c for v, c in compared.items() if c["rows"] or c["skipped"]}
