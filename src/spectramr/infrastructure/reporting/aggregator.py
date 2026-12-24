r"""Tidy-DataFrame aggregator for the reporting pipeline.

Per `TODO/report_step` Phase 3: a single ``aggregate(experiment_dir)``
call merges the per-step training log, validation log, any final
evaluation JSON, the per-arm ``final_metrics.json`` (best/final scalars),
and the run-level ``run_summary.json`` facts (params, throughput,
wall-time) into a long-format DataFrame:

    columns: run_id, method, seed, epoch, step, metric, value, split

``split`` values: ``train`` / ``val`` (per-step), ``test`` (eval JSON),
``best`` / ``final`` (final_metrics.json), ``run`` (run_summary.json); the
``psnr_vs_nfe`` / ``psnr_vs_cfg`` rows of ``sampler_sweep.json`` are ``sweep`` rows
whose ``step`` is the grid value (no comparison phase reads them).

Plotters consume only this canonical shape, so adding a new figure type
never requires re-parsing logs.

The aggregator is intentionally tolerant — if any of the expected
artifacts are missing, the corresponding rows are simply absent
(plotters that need them will report a clear "no data" message rather
than crashing the run).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from spectramr.core.run_artifacts import FINAL_EVAL_JSON, INFERENCE_SUBDIR, SAMPLER_SWEEP_JSON

from .aggregator_flatten import (
    _flatten_eval_json,
    _flatten_final_metrics,
    _flatten_run_summary,
    _melt_metrics_csv,
)
from .learning_curve import stamp_few_shot_columns
from .metric_names import annotate_frame
from .sampler_sweep_rows import sweep_rows

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperimentArtifacts:
    """Discovered artifact paths for a single experiment run."""

    experiment_dir: Path
    training_metrics_csv: Path | None
    validation_metrics_csv: Path | None
    final_eval_json: Path | None
    final_metrics_json: Path | None
    config_yaml: Path | None
    run_summary_json: Path | None
    report_cases_dir: Path | None
    #: Where ``final_eval_json`` came from; see :func:`eval_source`.
    eval_source: str = "none"


def eval_source(experiment_dir: str | Path, test_dir: str | Path | None = None) -> str:
    """``inference`` when ``campaign infer`` re-ran the test pass, ``training`` for the run's own, else ``none``.

    ``test_dir`` names one reverse-keyed pass (``inference/reverse_<key>/``) to read instead.
    """
    p = Path(experiment_dir)
    if test_dir is not None:
        return "inference" if (Path(test_dir) / FINAL_EVAL_JSON).exists() else "none"
    if (p / INFERENCE_SUBDIR / "final_eval.json").exists():
        return "inference"
    return "training" if (p / "final_eval.json").exists() else "none"


def discover_artifacts(
    experiment_dir: str | Path, test_dir: str | Path | None = None
) -> ExperimentArtifacts:
    """Walk an experiment output directory looking for the canonical files.

    Recognises the layout produced by `src/pipelines/train.py`:

        <experiment_dir>/
          ├── logs/
          │   ├── training_metrics.csv
          │   ├── validation_metrics.csv
          │   └── run_summary.json   (optional)
          ├── final_eval.json        (optional, written by inference pipelines)
          ├── inference/final_eval.json  (optional, `campaign infer`; read in preference)
          ├── final_metrics.json     (optional, per-arm campaign contract)
          ├── run_summary.json       (optional, run-level facts)
          └── config.yaml            (optional snapshot)

    ``test_dir`` replaces only the test pass: a reverse-keyed re-run of the same weights.
    """
    p = Path(experiment_dir)
    logs = p / "logs"
    source = eval_source(p, test_dir)
    # The re-run test pass (`campaign infer`) is the report's inference phase when it exists; the
    # training-time one stays on disk beside it for comparison.
    final_eval = p / INFERENCE_SUBDIR / "final_eval.json" if source == "inference" else p / "final_eval.json"
    if test_dir is not None:
        final_eval = Path(test_dir) / FINAL_EVAL_JSON
    # run_summary.json historically lived under logs/; the training pipeline
    # now writes it at the run root — accept either location.
    run_summary = next(
        (c for c in (p / "run_summary.json", logs / "run_summary.json") if c.exists()),
        None,
    )
    return ExperimentArtifacts(
        experiment_dir=p,
        training_metrics_csv=(logs / "training_metrics.csv")
        if (logs / "training_metrics.csv").exists()
        else None,
        validation_metrics_csv=(logs / "validation_metrics.csv")
        if (logs / "validation_metrics.csv").exists()
        else None,
        final_eval_json=final_eval if source != "none" else None,
        eval_source=source,
        final_metrics_json=(p / "final_metrics.json")
        if (p / "final_metrics.json").exists()
        else None,
        config_yaml=(p / "config.yaml") if (p / "config.yaml").exists() else None,
        run_summary_json=run_summary,
        report_cases_dir=(p / "report_cases") if (p / "report_cases").exists() else None,
    )


def aggregate(
    experiment_dir: str | Path,
    *,
    method_name: str | None = None,
    run_id: str | None = None,
    test_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Build the canonical long-format DataFrame for a single experiment.

    Args:
        experiment_dir: Root output directory of one training run.
        method_name: Tag for the ``method`` column. Defaults to the
            directory's basename.
        run_id: Tag for the ``run_id`` column. Defaults to ``method_name``.
        test_dir: A reverse-keyed ``inference/reverse_<key>/`` pass whose
            ``final_eval.json`` is the test phase; train/val rows stay the run's.

    Returns:
        Long-format DataFrame with columns
        ``[run_id, method, split, step, metric, value]`` plus the parsed
        ``base_metric`` / ``acceleration`` / ``headline`` columns
        (:mod:`.metric_names`), and ``subject_id`` where the eval JSON provided
        per-subject data.
    """
    artifacts = discover_artifacts(experiment_dir, test_dir)
    method = method_name or artifacts.experiment_dir.name
    rid = run_id or method

    parts = [
        _melt_metrics_csv(artifacts.training_metrics_csv, "train", rid, method),
        _melt_metrics_csv(artifacts.validation_metrics_csv, "val", rid, method),
        _flatten_eval_json(artifacts.final_eval_json, rid, method),
        _flatten_final_metrics(artifacts.final_metrics_json, rid, method),
        _flatten_run_summary(artifacts.run_summary_json, rid, method),
        # The sweep is written beside whichever test pass the report reads.
        sweep_rows(
            artifacts.final_eval_json.parent / SAMPLER_SWEEP_JSON
            if artifacts.final_eval_json is not None
            else None,
            rid,
            method,
        ),
    ]
    parts = [p for p in parts if p is not None and not p.empty]
    if not parts:
        logger.warning("No metric artifacts found under %s", experiment_dir)
        return pd.DataFrame(columns=["run_id", "method", "split", "step", "metric", "value"])
    frame = annotate_frame(pd.concat(parts, ignore_index=True, sort=False))
    return stamp_few_shot_columns(frame, artifacts.experiment_dir)


def aggregate_many(
    experiment_dirs: list[str | Path],
    *,
    method_names: list[str] | None = None,
    test_dirs: list[Path | None] | None = None,
) -> pd.DataFrame:
    """Build a tidy DataFrame across multiple runs (e.g. multiple seeds).

    If ``method_names`` is None, each run's directory basename becomes its
    method tag — group by ``method`` to aggregate over seeds at plot time.
    ``test_dirs`` gives each run a reverse-keyed test pass, or ``None`` for its own.
    """
    if test_dirs is not None and len(test_dirs) != len(experiment_dirs):
        raise ValueError(
            f"test_dirs len {len(test_dirs)} != experiment_dirs len {len(experiment_dirs)}"
        )
    if method_names is not None and len(method_names) != len(experiment_dirs):
        raise ValueError(
            f"method_names len {len(method_names)} != experiment_dirs len {len(experiment_dirs)}"
        )
    frames: list[pd.DataFrame] = []
    for i, d in enumerate(experiment_dirs):
        m = method_names[i] if method_names is not None else None
        t = test_dirs[i] if test_dirs is not None else None
        frames.append(
            aggregate(d, method_name=m, run_id=f"{m or Path(d).name}_run{i}", test_dir=t)
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)
