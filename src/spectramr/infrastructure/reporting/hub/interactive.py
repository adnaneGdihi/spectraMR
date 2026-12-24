"""The run page's per-case views: group IQM, 2-D and 3-D viewers, distributions, agreement.

Built at hub time from what the end-of-run report recorded (``report_cases/`` and
``per_call_metrics.csv``), with the same loaders and plotly builders, and at the validation
pass the report selected. A run that recorded neither gets no section and costs nothing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from spectramr.infrastructure.reporting.dashboard.shell import Section

from .discover import read_json

logger = logging.getLogger(__name__)

PER_CALL = "per_call_metrics.csv"
CASES = "report_cases"


def _inputs(run: Path) -> tuple[pd.DataFrame | None, dict]:
    from spectramr.infrastructure.reporting.aggregator import aggregate
    from spectramr.infrastructure.reporting.cases.loader import load_report_cases
    from spectramr.infrastructure.reporting.views import checkpoint_steps

    per_call = None
    if (run / PER_CALL).exists():
        try:
            per_call = pd.read_csv(run / PER_CALL)
        except (OSError, ValueError) as exc:
            logger.warning("unreadable %s (%s)", run / PER_CALL, exc)
    if not (run / CASES).is_dir():
        return per_call, {}
    df = aggregate(run, method_name=run.name)
    step = next(iter(checkpoint_steps(df).values()), None) if not df.empty else None
    task = (read_json(run / "resolved_config.json").get("reporting") or {}).get("task") or "default"
    return per_call, load_report_cases(run, task=str(task), step=step)


def interactive_sections(run: Path) -> list[Section]:
    """Plotly sections for ``run``; empty when it recorded no cases and no per-call metrics."""
    from spectramr.infrastructure.reporting import interactive as itv

    if not ((run / PER_CALL).exists() or (run / CASES).is_dir()) or not itv.has_plotly():
        return []
    try:
        per_call, cases = _inputs(run)
    except Exception as exc:  # one run's unreadable record must not sink the hub build
        logger.warning("per-case views for %s skipped (%s)", run, exc)
        return []
    preds = cases.get("predictions_df")
    images = cases.get("cases_kspace") or cases.get("cases_sr") or cases.get("cases_synth")
    views = (
        (
            "group-iqm",
            "Group IQM distribution",
            itv.group_iqm_div(per_call_df=per_call, predictions_df=preds),
        ),
        ("viewer-2d", "Per-subject viewer (2-D)", itv.subject_viewer_2d_div(images)),
        ("viewer-3d", "Volume viewer (3-D)", itv.volume_viewer_3d_div(images)),
        (
            "case-distribution",
            "Per-case metric distribution",
            itv.metric_distribution_div(per_call_df=per_call, predictions_df=preds),
        ),
        ("agreement", "Method agreement (Bland-Altman)", itv.comparison_div(predictions_df=preds)),
    )
    return [Section(sid, title, div) for sid, title, div in views if div]
