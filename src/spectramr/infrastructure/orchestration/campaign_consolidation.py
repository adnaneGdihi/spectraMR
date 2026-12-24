"""The campaign-level ``consolidation_report.json`` of ``campaign evaluate`` (SPEC-LIFECYCLE-001 C6, X9).

Each arm's run directory holds the report of its one seed; the release gate reads one file in the campaign
directory. The merge keeps every arm's rows (the seed count is the gate's to enforce) and one candidate
entry per (name, weight checksum), so a checksum shared inside one arm still shows. ``declared`` is the
candidate names the campaign's consolidate-stage operation arms promised. Host-side, once per evaluate.
"""

import logging
from pathlib import Path

from pydantic import ValidationError

from spectramr.config.io import read_yaml_dict
from spectramr.infrastructure.orchestration.campaign_state import CampaignState
from spectramr.infrastructure.reporting.consolidation_assemble import declared_candidates
from spectramr.infrastructure.reporting.consolidation_report import (
    ConsolidationReport,
    load_consolidation_report,
    write_consolidation_report,
)

logger = logging.getLogger(__name__)

__all__ = ["emit_consolidation_report"]


def _declared(state: CampaignState) -> tuple[str, ...]:
    names: dict[str, None] = {}
    for exp in state.experiments:
        raw = read_yaml_dict(exp.config_path) if Path(exp.config_path).is_file() else None
        if isinstance(raw, dict) and isinstance(raw.get("operation"), str):
            names.update(dict.fromkeys(declared_candidates(raw["operation"])))
    return tuple(names)


def _arm_reports(state: CampaignState) -> list[ConsolidationReport]:
    reports = []
    for exp in sorted(state.experiments, key=lambda e: e.name):
        if not exp.output_dir or not (Path(exp.output_dir) / "consolidation_report.json").is_file():
            continue
        try:
            reports.append(load_consolidation_report(exp.output_dir))
        except ValidationError as exc:
            logger.warning(
                "arm %s: malformed consolidation_report.json (%d error(s)); not merged",
                exp.name,
                exc.error_count(),
            )
    return reports


def emit_consolidation_report(state: CampaignState) -> Path | None:
    """Write ``<campaign_dir>/consolidation_report.json``; ``None`` when no arm produced one."""
    reports = _arm_reports(state)
    if not reports:
        return None
    first = reports[0]
    candidates = {(c.name, c.weight_checksum): c for r in reports for c in r.candidates}
    merged = first.model_copy(
        update={
            "candidates": tuple(candidates.values()),
            "rows": tuple(row for r in reports for row in r.rows),
            "worst_group": tuple(w for r in reports for w in r.worst_group),
            "declared": _declared(state),
        }
    )
    return write_consolidation_report(state.campaign_dir, merged)
