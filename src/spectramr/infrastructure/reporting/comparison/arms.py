r"""Load a set of runs ("arms") as one comparable frame for the cross-run report.

Three inputs, each read at the pass :mod:`..views` selects for that arm:

* the tidy metric frame (:func:`..aggregator.aggregate_many`), one ``method`` per arm;
* per-case rows from each arm's ``per_call_metrics.csv`` (:mod:`..per_case`), or
  from its per-slice ``validation_batches.csv`` when it wrote none (:mod:`.slice_cases`);
* image cases, from the validation PNG drops when every arm has them (the same
  validation slices for every arm) and from ``report_cases/`` otherwise.

Image cases are aligned across arms *by target content*, never by position or
name: two arms' "case 0" are compared only if they show the same reference
slice. Arms whose references cannot be aligned contribute no mosaic row.

An arm whose ``run_summary.json`` records a crash (:mod:`..run_status`) is
dropped before any of the three is read, so no table or figure shows its
numbers; :attr:`Arms.excluded` keeps it for the summary and the manifest.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from spectramr.core.run_artifacts import FINAL_EVAL_JSON, keyed_inference_dirs

from ..aggregator import aggregate_many
from ..batch import discover_run_dirs
from ..cases.loader import load_image_pair_cases
from ..per_case import call_unit, per_case_rows, read_per_call, validation_batch_size
from ..run_status import RunStatus, log_status, read_run_status
from ..views import checkpoint_steps
from .arms_alignment import _image_cases
from .slice_cases import slice_case_rows

logger = logging.getLogger(__name__)


@dataclass
class Arms:
    """Everything the comparison plotters read, keyed by arm label."""

    labels: list[str]
    run_dirs: dict[str, Path]
    df: pd.DataFrame
    steps: dict[str, int] = field(default_factory=dict)
    per_case: pd.DataFrame = field(default_factory=pd.DataFrame)
    cases: dict[str, list[dict]] = field(default_factory=dict)
    view: str = "selected"
    call_unit: str = "validation calls (batch means)"
    #: what one unaccelerated ``per_case`` row is: "slices" when every arm has slice rows
    case_unit: str = "slices"
    #: completion state of every tabulated arm (``ok`` or ``unknown``)
    status: dict[str, RunStatus] = field(default_factory=dict)
    #: crashed arms left out of every table and figure, with their run dirs
    excluded: dict[str, RunStatus] = field(default_factory=dict)
    excluded_dirs: dict[str, Path] = field(default_factory=dict)
    #: ``metadata.comparison_note`` of each arm that declares one
    notes: dict[str, str] = field(default_factory=dict)
    #: the reverse-keyed test pass a ``<arm>@<key>`` variant reads instead of its arm's own
    test_dirs: dict[str, Path] = field(default_factory=dict)


def comparison_note(run: Path) -> str | None:
    """``metadata.comparison_note`` from the run's ``resolved_config.json``.

    A run without the file, or one trained before the field existed, has no
    note; a note that is present but not a string raises.
    """
    import json

    try:
        meta = json.loads((Path(run) / "resolved_config.json").read_text()).get("metadata")
    except OSError:
        return None
    note = (meta or {}).get("comparison_note")
    if note is not None and not isinstance(note, str):
        raise ValueError(f"{run}: metadata.comparison_note must be a string, got {note!r}")
    return note or None


def short_labels(names: list[str]) -> list[str]:
    """Strip the underscore-delimited prefix and suffix every name shares."""
    if len(names) < 2:
        return list(names)
    parts = [n.split("_") for n in names]
    head = 0
    while all(len(p) > head + 1 for p in parts) and len({p[head] for p in parts}) == 1:
        head += 1
    tail = 0
    while all(len(p) > head + tail + 1 for p in parts) and len({p[-1 - tail] for p in parts}) == 1:
        tail += 1
    out = ["_".join(p[head : len(p) - tail]) for p in parts]
    return out if len(set(out)) == len(out) else list(names)


def default_labels(run_dirs: list[Path]) -> list[str]:
    """Basenames (parent-qualified when two collide) with the shared prefix and suffix stripped."""
    names = [r.name for r in run_dirs]
    if len(set(names)) != len(names):
        # same basename in different folders (seeds, repeats): qualify by parent
        names = [f"{r.parent.name}_{r.name}" for r in run_dirs]
    return short_labels(names)


def with_reverse_passes(
    run_dirs: list[Path], labels: list[str] | None = None
) -> tuple[list[Path], list[str], list[Path | None]]:
    """Each run, then one ``<label>@<key>`` variant per keyed test pass under it.

    A variant is the same run (same weights, training and validation rows) whose test phase is
    ``inference/<keyed pass>/final_eval.json``, keyed by
    :func:`~spectramr.core.run_artifacts.pass_key_of` (``reverse_<k>`` -> ``<k>``,
    ``override_<h>`` as is); a keyed folder without one is left out, logged.
    """
    base = list(labels) if labels else default_labels(run_dirs)
    if len(base) != len(run_dirs):
        raise ValueError(f"{len(base)} labels for {len(run_dirs)} runs")
    runs: list[Path] = []
    out: list[str] = []
    tests: list[Path | None] = []
    for label, run in zip(base, run_dirs, strict=True):
        runs.append(run)
        out.append(label)
        tests.append(None)
        for key, test_dir in keyed_inference_dirs(run).items():
            if not (test_dir / FINAL_EVAL_JSON).is_file():
                logger.warning("%s: no final_eval.json; keyed pass %r left out", test_dir, key)
                continue
            runs.append(run)
            out.append(f"{label}@{key}")
            tests.append(test_dir)
    return runs, out, tests


def resolve_runs(roots: list[str | Path]) -> list[Path]:
    """Every run directory named by, or found under, ``roots``; order kept."""
    runs: list[Path] = []
    for root in roots:
        for run in discover_run_dirs(root):
            if run not in runs:
                runs.append(run)
    return runs


def _case_rows(run: Path, *, step: int | None, label: str) -> tuple[pd.DataFrame, bool]:
    """Per-slice rows keyed by subject, contrast and slice; per-call rows only to fill gaps.

    Returns ``(rows, keyed_by_slice)``. Per-call rows are batch means paired across arms by
    position, which pairs different slices whenever batch sizes or loader order differ, so
    they supply only what the slice rows lack: a run with no slice rows, or the
    acceleration-qualified metrics (``psnr@R8``) cascading validation logs per call.
    """
    rows = slice_case_rows(run, step=step, run_id=label, method=label)
    per_call = read_per_call(run)
    calls = (
        per_case_rows(per_call, step=step, run_id=label, method=label)
        if per_call is not None
        else pd.DataFrame()
    )
    if rows.empty:
        return calls, calls.empty
    if calls.empty or "acceleration" not in calls:
        return rows, True
    have = set(zip(rows["base_metric"], rows["acceleration"].fillna(-1.0), strict=True))
    extra = calls[calls["acceleration"].notna()]
    extra = extra[[(m, a) not in have for m, a in zip(extra["base_metric"], extra["acceleration"], strict=True)]]
    return (pd.concat([rows, extra], ignore_index=True) if not extra.empty else rows), True


def load_arms(
    runs: list[str | Path],
    *,
    labels: list[str] | None = None,
    view: str = "selected",
    with_images: bool = True,
    test_dirs: list[Path | None] | None = None,
) -> Arms:
    """Load ``runs`` for comparison; ``labels`` default to :func:`default_labels`.

    ``test_dirs`` (from :func:`with_reverse_passes`) gives a run a keyed test pass.
    """
    run_dirs = [Path(r) for r in runs]
    if len(run_dirs) < 2:
        raise ValueError(f"a comparison needs at least two runs, got {len(run_dirs)}")
    if not labels:
        labels = default_labels(run_dirs)
    labels = list(labels)
    if len(labels) != len(run_dirs):
        raise ValueError(f"{len(labels)} labels for {len(run_dirs)} runs")
    if len(set(labels)) != len(labels):
        raise ValueError(f"arm labels must be unique, got {labels}; pass distinct --labels")
    tests = dict(zip(labels, test_dirs or [None] * len(labels), strict=True))
    # Labels are fixed over every run first, so excluding one never renames the rest.
    status = {lab: read_run_status(run) for lab, run in zip(labels, run_dirs, strict=True)}
    excluded = {lab: s for lab, s in status.items() if s.state == "failed"}
    for lab, s in status.items():
        log_status(lab, s, action="excluded" if lab in excluded else "kept and marked")
    pairs = list(zip(labels, run_dirs, strict=True))
    excluded_dirs = {lab: run for lab, run in pairs if lab in excluded}
    kept = [(lab, run) for lab, run in pairs if lab not in excluded]
    if len(kept) < 2:
        named = ", ".join(f"{lab} ({s.label})" for lab, s in excluded.items())
        raise ValueError(
            f"a comparison needs at least two finished runs; {len(kept)} left after "
            f"excluding crashed runs: {named}"
        )
    labels = [lab for lab, _ in kept]
    run_dirs = [run for _, run in kept]
    df = aggregate_many(
        run_dirs, method_names=labels, test_dirs=[tests[lab] for lab in labels] if test_dirs else None
    )
    by_run = checkpoint_steps(df, view)
    steps = {
        lab: by_run[f"{lab}_run{i}"] for i, lab in enumerate(labels) if f"{lab}_run{i}" in by_run
    }
    loaded = [
        _case_rows(run, step=steps.get(lab), label=lab)
        for lab, run in zip(labels, run_dirs, strict=True)
    ]
    frames = [f for f, _ in loaded if not f.empty]
    per_case = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    by_slice = all(keyed for f, keyed in loaded if not f.empty)
    arms = Arms(
        labels,
        dict(zip(labels, run_dirs, strict=True)),
        df,
        steps,
        per_case,
        view=view,
        call_unit=call_unit([validation_batch_size(r) for r in run_dirs]),
        case_unit="slices" if by_slice else call_unit([validation_batch_size(r) for r in run_dirs]),
        status={lab: status[lab] for lab in labels},
        excluded=excluded,
        excluded_dirs=excluded_dirs,
    )
    arms.test_dirs = {lab: d for lab in labels if (d := tests[lab]) is not None}
    arms.notes = {
        lab: note
        for lab, run in zip(labels, run_dirs, strict=True)
        if (note := comparison_note(run)) is not None
    }
    if with_images:
        prefer_png = all(load_image_pair_cases(r, max_cases=1) for r in run_dirs)
        arms.cases = {
            lab: _image_cases(run, steps.get(lab), prefer_png)
            for lab, run in zip(labels, run_dirs, strict=True)
        }
    return arms


__all__ = [
    "Arms",
    "default_labels",
    "load_arms",
    "resolve_runs",
    "short_labels",
    "with_reverse_passes",
]
