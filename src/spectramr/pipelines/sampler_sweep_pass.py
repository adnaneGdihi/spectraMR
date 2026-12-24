"""The ``validation.sampling.sweep`` points: one extra held-out test pass per grid value.

Runs after the headline test pass, on the same built strategy and weights. Each point sets
one sampler argument through the strategy's sweep seam (no rebuild, rule 26), scores the
test loader with the validation loop, and leaves ``final_eval.json`` and
``test_metrics.json`` untouched. Every point draws the same noise: the validation forwards
pin their draws to the batch index, and the admission refused unseeded samplers at launch.

Output, one file so the provenance is stamped once and the report reads one place:
``<run>/sampler_sweep.json`` = ``{"provenance": {...}, "points": [{"value", "metrics",
"n_cases", "sampler_reads"}], "status", "failure"}``, plus each point's per-slice rows under
``<run>/test/sweep/<axis>_<value>/`` for paired analysis.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

from spectramr.core.run_artifacts import SAMPLER_SWEEP_JSON, SWEEP_SUBDIR
from spectramr.core.seeding import run_seed
from spectramr.infrastructure.distributed.distributed_training import synchronize_across_ranks
from spectramr.infrastructure.reporting.metric_names import SPLIT_PREFIXES
from spectramr.infrastructure.training.sampler_sweep import sweep_facts_of, sweep_point

logger = logging.getLogger(__name__)

#: What a point's ``value`` is on each axis; stamped so a reader never infers it.
STEP_SEMANTICS: dict[str, str] = {
    "nfe": (
        "declared reverse step count handed to the sampler, not a measured call count: the "
        "network call count of a cold reverse loop may differ from it by one (stand-ins: "
        "replace_freeze_dc 4 -> 4 and 16 -> 16; additive_normalized, reveal_refine_dc and "
        "replace_freeze_dc_t0 4 -> 5 and 16 -> 17; a radial arm 16 -> 15), field-guided CFG "
        "calls it twice per step "
        "when the guidance scale != 1; the point's reverse_effective_steps metric, where the "
        "sampler reports it, is the measured count"
    ),
    "cfg": "classifier-free guidance scale; 1 is plain conditional sampling",
}


def point_name(axis: str, value: float) -> str:
    """``nfe_16`` / ``cfg_2.5``: the point's directory name (never parsed back)."""
    return f"{axis}_{int(value) if float(value).is_integer() else value:g}"


def _bare(metric: str) -> str:
    for prefix in SPLIT_PREFIXES:
        if metric.startswith(prefix):
            return metric[len(prefix) :]
    return metric


def _n_rows(rows_csv: Path) -> int | None:
    if not rows_csv.is_file():
        return None
    with rows_csv.open(newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _score_point(
    loop: Any, strategy: Any, sweep: Any, value: float, test_dir: Path, iteration: int
) -> dict[str, Any]:
    point_dir = test_dir / SWEEP_SUBDIR / point_name(sweep.axis, value)
    point_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("validation_batches.csv", "validation_metrics.csv"):  # appended to
        (point_dir / stale).unlink(missing_ok=True)
    error: Exception | None = None
    metrics: dict[str, Any] = {}
    reads = 0
    try:
        with sweep_point(strategy, sweep.axis, value) as point:
            metrics = loop.evaluate(
                iteration=iteration,
                epoch=0,
                csv_file=point_dir / "training_metrics.csv",
                split="test",
                publish_cascade=False,  # the run's cascading CSV holds the headline pass only
            )
        reads = point.reads
    except Exception as exc:  # decided together with the other ranks below
        error = exc
    # Both decisions are collectives every rank enters, so no rank is left waiting on a peer.
    reads_max = int(synchronize_across_ranks(float(reads), "max"))
    peer_failed = synchronize_across_ranks(0.0 if error is None else 1.0, "max") > 0
    if error is not None:
        raise error
    if peer_failed:
        raise RuntimeError(f"another rank failed while scoring {sweep.axis}={value:g}")
    if reads_max == 0:
        raise RuntimeError(
            f"validation.sampling.sweep {sweep.axis}={value:g}: no validation sampler of "
            f"{type(strategy).__name__} read the swept value, so this point would score "
            "the configured sampler under the swept label."
        )
    logger.info("[SamplerSweep] %s=%g scored (%d sampler reads)", sweep.axis, value, reads)
    return {
        "value": float(value),
        "metrics": {_bare(k): float(v) for k, v in metrics.items()},
        "n_cases": _n_rows(point_dir / "validation_batches.csv"),
        "sampler_reads": reads,
    }


def run_sampler_sweep(
    loop: Any,
    strategy: Any,
    config: Any,
    run_dir: Path,
    test_dir: Path,
    *,
    iteration: int,
    weights: str,
    weights_iteration: int | None,
    write: bool,
) -> dict[str, Any] | None:
    """Score every grid point; ``None`` when no sweep is declared.

    Every rank takes part (the validation loop reduces across ranks); only ``write`` writes
    ``sampler_sweep.json``. A point that fails (never reached a sampler, which would score the
    configured sampler under the swept label, or raised) stops the grid; it is logged at ERROR
    and recorded as ``status: "failed"`` with the completed points, never raised.
    """
    validation = config.validation
    sampling = validation.sampling if validation is not None else None
    sweep = getattr(sampling, "sweep", None)
    if sweep is None:
        return None
    points: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    for value in sweep.values:
        try:
            points.append(_score_point(loop, strategy, sweep, value, Path(test_dir), iteration))
        except Exception as exc:  # recorded in the artifact below; the headline is unaffected
            logger.error(
                "[SamplerSweep] %s=%g failed, sweep stopped after %d point(s): %r",
                sweep.axis, value, len(points), exc, exc_info=True,
            )  # fmt: skip
            failure = {"value": float(value), "error": f"{type(exc).__name__}: {exc}"}
            break
    payload = {
        "provenance": {
            "axis": sweep.axis,
            "values": [float(v) for v in sweep.values],
            "step_semantics": STEP_SEMANTICS[sweep.axis],
            "strategy": type(strategy).__name__,
            "step_consumer": sweep_facts_of(strategy).step_consumer,
            "seed": run_seed(),
            "weights": weights,
            "weights_iteration": None if weights_iteration is None else int(weights_iteration),
            "iteration": int(iteration),
            "split": "test",
        },
        "status": "complete" if failure is None else "failed",
        "failure": failure,
        "points": points,
    }
    if write:
        (Path(run_dir) / SAMPLER_SWEEP_JSON).write_text(json.dumps(payload, indent=2))
    return payload


__all__ = ["STEP_SEMANTICS", "point_name", "run_sampler_sweep"]
