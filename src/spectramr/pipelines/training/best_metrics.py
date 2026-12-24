"""Best-so-far metric summaries read from the training and validation CSVs."""

import logging
from pathlib import Path

from spectramr.core.seeding import SEED_STAMP_COLUMNS
from spectramr.infrastructure.training.validation_rows import validation_csv_for

logger = logging.getLogger(__name__)


def _column_higher_is_better(key: str) -> bool | None:
    """Resolve a CSV column's optimization direction through the metric SSOT.

    Delegates to :func:`~spectramr.core.metrics.metric_directions.resolve_direction`
    — the non-fatal sibling built for exactly this caller shape, a sweep over
    *arbitrary* columns rather than a decision from a named metric.

    This used to re-implement the lookup by scanning ``METRIC_HIGHER_IS_BETTER``
    for the longest entry appearing as a raw character substring. Two failures
    followed from that, both measured: it matched ``mad`` inside ``made``, so
    ``train_made_up`` resolved to a direction instead of ``None``; and it read the
    table directly, so registry-declared directions, aliases and
    ``NON_REGISTRY_METRIC_DIRECTIONS`` were invisible to it. The SSOT matches whole
    underscore-delimited token runs, which is what makes ``val_robust_mri_psnr_2x``
    resolve while ``totally_made_up_metric`` does not.

    Returns ``None`` for a column the SSOT declines to resolve; the caller records
    no ``_best`` for it rather than guessing.
    """
    from spectramr.core.metrics.metric_directions import resolve_direction

    return resolve_direction(key)


def _select_current_run_rows(rows: list[dict]) -> list[dict]:
    """Keep only the rows the CURRENT run appended to a shared metrics CSV.

    ``logs/training_metrics.csv`` lives in the arm's output directory and is APPENDED
    to by every run that writes there, so a naive pass over the file summarises an
    arbitrary blend of runs (issue #586: an exp_11 CSV held five of them, and
    ``final_metrics.json`` reported a 07-26 run's bests as a 07-28 run's). The
    ``iteration`` column is monotonically increasing within a run and RESETS when a new
    one starts, so the current run is the final non-decreasing segment.

    Rows with no usable ``iteration`` cannot be windowed; they are returned unchanged so
    callers keep the old behaviour rather than silently losing data.
    """
    start = 0
    previous: int | None = None
    for index, row in enumerate(rows):
        raw = row.get("iteration")
        try:
            current = int(float(raw))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return rows
        if previous is not None and current <= previous:
            start = index
        previous = current
    return rows[start:]


def _summarise_best_metrics_from_csv(
    csv_path: str | None, final_iteration: int | None = None
) -> dict[str, float]:
    """Read the run's metrics CSVs and return per-column best values.

    Reads the training CSV **and** the validation CSV beside it
    (:func:`validation_csv_for`). Reading only the training file is issue #481:
    validation writes to its own CSV, `training_metrics.csv` declares `val_*`
    columns it never populates, and this function fed `final_metrics.best` from
    the training file alone -- so every headline artifact of a run said validation
    produced nothing, on runs where validation ran and produced numbers that were
    in fact alarming (val_psnr ~6 dB against train_psnr ~30 dB). The metric was
    computed; the surface a reader consults never showed it.

    "Best" direction comes from the metric-direction SSOT via
    :func:`_column_higher_is_better`. A column it declines to resolve gets no
    entry at all rather than a guessed one.

    Only the CURRENT run's rows are considered (issue #586), via two filters:

    1. :func:`_select_current_run_rows` keeps the final non-decreasing ``iteration``
       segment, dropping earlier runs appended to the same file.
    2. ``final_iteration`` (the last iteration THIS run actually reached) drops rows
       beyond it. This is what catches the case segment-detection cannot: a run shorter
       than ``logging.log_interval`` writes NO rows, so the final segment still belongs
       to the previous run. Every one of its iterations exceeds this run's, so the
       window empties and ``best`` is ``{}`` -- reporting nothing instead of another
       run's curve.
    """
    if not csv_path:
        return {}

    summary: dict[str, float] = {}
    # Training first, then validation. Both are windowed to this run independently
    # because they are written on different cadences (`log_interval` vs
    # `validation.schedule.interval_steps`) and a run can produce rows in one and
    # none in the other.
    undeclared: set[str] = set()
    for path in (Path(csv_path), validation_csv_for(csv_path)):
        _fold_best_from_csv(path, final_iteration, summary, undeclared)
    if undeclared:
        # Say what was dropped. Recording no `_best` for an undeclared column is
        # right -- inventing a direction is what made `best_metric_name: lpips`
        # maximize LPIPS -- but doing it in SILENCE just moves the defect: a
        # reader looking for `val_residual_norm_best` finds nothing and cannot
        # tell "no declared direction" from "never measured". Named once here,
        # the fix is a one-line entry in `metric_directions`.
        logger.info(
            "final_metrics: %d column(s) have no declared optimization direction "
            "and so carry no `_best` entry: %s. Declare them in "
            "core/metrics/metric_directions.py if a best value is meaningful "
            "(it is not, for grad_norm or lr).",
            len(undeclared),
            ", ".join(sorted(undeclared)),
        )
    return summary


def _fold_best_from_csv(
    path: Path,
    final_iteration: int | None,
    summary: dict[str, float],
    undeclared: set[str] | None = None,
) -> None:
    """Fold one CSV's per-column extrema into ``summary`` (mutated in place).

    Columns with no declared direction are collected into ``undeclared`` rather
    than being dropped without trace; the caller reports them once.
    """
    import csv as _csv

    if not path.exists():
        return

    with open(path, newline="") as fh:
        rows = _select_current_run_rows(list(_csv.DictReader(fh)))
        if final_iteration is not None:
            kept = []
            for row in rows:
                try:
                    if int(float(row.get("iteration"))) <= final_iteration:  # type: ignore[arg-type]
                        kept.append(row)
                except (TypeError, ValueError):
                    kept.append(row)
            rows = kept
        for row in rows:
            for key, raw in row.items():
                if key in ("iteration", "epoch", *SEED_STAMP_COLUMNS) or raw in (None, "", "nan"):
                    continue
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    continue
                # One resolver, and no fallback guess. The deleted fallback was a
                # 6-substring test (`psnr`/`ssim`/`accuracy`/`dice`/`f1`/`iou`) that
                # could only ever FLIP a column to maximize, and it fired precisely
                # where the SSOT had declined to resolve -- i.e. where there was no
                # declaration to justify the flip. `metric_directions` documents that
                # exact heuristic as the bug that made `best_metric_name: lpips`
                # maximize LPIPS; it should not survive one layer up.
                higher_better = _column_higher_is_better(key)
                if higher_better is None:
                    # Undeclared: record no "best" rather than inventing a direction.
                    # A "best grad_norm" or "best lr" is not a quantity. Collected
                    # so the caller can name what it dropped -- a silent omission
                    # is indistinguishable from "that metric was never measured".
                    if undeclared is not None:
                        undeclared.add(key)
                    continue
                stat_key = f"{key}_best"
                if stat_key not in summary:
                    summary[stat_key] = value
                else:
                    summary[stat_key] = (
                        max(summary[stat_key], value)
                        if higher_better
                        else min(summary[stat_key], value)
                    )


def _extract_es_best(early_stopping_service: object | None) -> float | None:
    if early_stopping_service is None:
        return None
    value = getattr(early_stopping_service, "best_value", None)
    return float(value) if value is not None else None


def _extract_es_best_iter(early_stopping_service: object | None) -> int | None:
    if early_stopping_service is None:
        return None
    value = getattr(early_stopping_service, "best_iteration", None) or getattr(
        early_stopping_service, "best_step", None
    )
    return int(value) if value is not None else None
