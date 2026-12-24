"""Cascade rows and input-fingerprint verdicts of a validation event."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.cascading_validation import aggregate_cascade_rows
from spectramr.core.validation_fingerprint import (
    FINGERPRINT_KEY,
    ValidationInputChangedError,
    changed_fingerprints,
    recorded_fingerprints,
    rescoped_fingerprints,
    scoped_fingerprint,
)


def _drain_cascade_rows(
    strategy: Any,
    metrics_service: Any,
    *,
    iteration: int,
    epoch: int,
    logging_service: Any = None,
    is_main_process: bool = True,
    fingerprinted: bool = True,
) -> int:
    """Aggregate, persist and clear the strategy's tall cascading sweep (#697).

    Returns the number of rows written, so "wrote nothing" is distinguishable
    from "was never called" -- the distinction the retired implementation could
    not make, because it built 45 column names and dropped every one of them.

    The strategy publishes one row per (val batch x severity point), because
    ``validation_step`` runs per batch and the cascade is not gated on
    ``batch_idx``. ``aggregate_cascade_rows`` collapses those to one row per
    severity point, matching how the suffixed ``val_*_<R>x`` columns beside them
    are averaged -- otherwise the two would carry different numbers under labels
    claiming the same measurement.

    Clearing is UNCONDITIONAL and outside the write branch. Rows accumulate per
    batch, so a rank that returns early without clearing would grow them without
    bound and carry one validation's measurements into the next. Duck-typed:
    most strategies have no cascade and no attribute, and that is not an error.

    Only the main process writes: every rank validates its own shard and so
    reaches this drain, but they share one output dir, and the writer's
    schema-evolution path renames-then-rewrites the file.

    Known limit: under DDP the written row covers the MAIN RANK'S SHARD, while
    the suffixed columns are all-reduced across ranks (``_all_reduce_val_metrics``).
    ``n_batches`` states the row's own provenance; a cross-rank reduction here
    is deliberately left out of scope rather than approximated silently.
    """
    rows = getattr(strategy, "_last_cascade_rows", None)
    if not rows:
        return 0
    strategy._last_cascade_rows = []
    writer = getattr(metrics_service, "log_cascading_validation", None) if is_main_process else None
    if is_main_process and writer is None and logging_service is not None:
        # Fail soft but LOUD. A silent return here would recreate exactly the
        # bug this replaced: values computed at real GPU cost and then dropped
        # with nothing in the log to say so (pitfall #16).
        logging_service.log_warning(
            f"[cascade] {len(rows)} cascading-validation row(s) computed at "
            f"iteration {iteration} but the metrics service "
            f"({type(metrics_service).__name__}) exposes no "
            "`log_cascading_validation` -- the R-sweep is NOT being recorded."
        )
    aggregated = aggregate_cascade_rows(rows) if writer is not None else []
    if not fingerprinted:
        # A test pass or an unrecorded re-score scores other data: it must never become the
        # reference the next validation pass is compared with.
        for row in aggregated:
            row.pop(FINGERPRINT_KEY, None)
    # Every rank reaches this drain; the verdict is rank 0's (it alone holds the CSV) and
    # is shared, so no rank walks into the next collective while rank 0 raises.
    if fingerprinted:
        verdict = None
        if aggregated:
            _scope_fingerprints(strategy, aggregated, logging_service)
            verdict = _input_fingerprint_verdict(
                strategy, metrics_service, aggregated, iteration, logging_service
            )
        verdict = _shared_verdict(verdict)
        if verdict is not None:
            raise ValidationInputChangedError(verdict)
    if writer is None:
        return 0
    return writer(aggregated, iteration=iteration, epoch=epoch)


def _dp_world_size() -> int:
    dist = torch.distributed
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _shared_verdict(verdict: str | None) -> str | None:
    """Rank 0's verdict on every rank (identity on a single process)."""
    if _dp_world_size() == 1:
        return verdict
    box = [verdict]
    torch.distributed.broadcast_object_list(box, src=0)
    return box[0]


def _scope_fingerprints(strategy: Any, rows: list[dict[str, Any]], logging_service: Any) -> None:
    """Tag each pass fingerprint with the shard layout and batch count it covers."""
    world_size = _dp_world_size()
    stamped = False
    for row in rows:
        value = row.get(FINGERPRINT_KEY)
        if value:
            row[FINGERPRINT_KEY] = scoped_fingerprint(
                value, world_size=world_size, n_batches=int(row.get("n_batches") or 0)
            )
            stamped = True
    if not stamped and not getattr(strategy, "_fingerprint_absent_logged", False):
        strategy._fingerprint_absent_logged = True
        if logging_service is not None:
            logging_service.log_info(
                "[cascade] this paradigm's cascade rows carry no input_fingerprint, so a change "
                "of validation input between passes is not detected for this run."
            )


def _input_fingerprint_verdict(
    strategy: Any,
    metrics_service: Any,
    rows: list[dict[str, Any]],
    iteration: int,
    logging_service: Any = None,
) -> str | None:
    """Why this pass must stop the run, or ``None``.

    The reference is the run's own cascading CSV, so the first pass after a resume is
    compared with the last pass before it. A CSV written before fingerprints existed has
    none, and the pass only records. A pass over a different shard layout or batch count
    is reported as not comparable. ``validation.gates.input_fingerprint: record`` turns
    the refusal into a warning for a deliberate change of validation data or masks.
    """
    csv_path = getattr(metrics_service, "cascading_csv", None)
    if csv_path is None:
        return None
    recorded = recorded_fingerprints(csv_path)
    rescoped = rescoped_fingerprints(rows, recorded)
    if rescoped and logging_service is not None:
        logging_service.log_warning(
            f"[cascade] validation pass at iteration {iteration} covers a different shard "
            f"layout or batch count than the last recorded pass ({'; '.join(rescoped)}); "
            "its scores are not comparable with earlier passes and are not checked against them."
        )
    changed = changed_fingerprints(rows, recorded)
    if not changed:
        return None
    gates = getattr(getattr(getattr(strategy, "config", None), "validation", None), "gates", None)
    policy = getattr(gates, "input_fingerprint", "enforce")
    message = (
        f"[cascade] validation pass at iteration {iteration} scored a different input than the "
        f"last pass recorded in {csv_path}: {'; '.join(changed)}. Scores before and after "
        "this point are not comparable, and neither are arms scored on different inputs."
    )
    if policy == "enforce":
        return (
            message + " Set validation.gates.input_fingerprint: record if the change is deliberate."
        )
    if logging_service is not None:
        logging_service.log_warning(message)
    return None
