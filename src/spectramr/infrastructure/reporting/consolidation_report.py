"""The consolidation report: raw, EMA, SWA and soup candidates, in-distribution and OOD (SPEC-LIFECYCLE-001 C6).

``consolidation_assemble`` writes ``<run_dir>/consolidation_report.json`` from the operation reports and
``append_ood_rows`` adds the OOD rows; ``campaign evaluate`` merges the arms' reports into the campaign-level
file the release gate reads.
"""

import json
import os
from collections import defaultdict
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from spectramr.config.schemas.evaluation_protocol import MIN_SEEDS
from spectramr.infrastructure.optimization.mode_connectivity import BarrierResult
from spectramr.infrastructure.optimization.norm_statistics import NormStatReport


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ParentFile(_Frozen):
    path: str
    fingerprint: str


class SelectionBlock(_Frozen):
    metric: str
    mode: Literal["min", "max"]
    split: str
    winner: str
    reason: str


class CandidateEntry(_Frozen):
    name: str
    part: str
    weight_checksum: str
    status: Literal["evaluated", "refused", "not_applicable"]
    refusal_reason: str | None = None
    bn: NormStatReport | None = None
    barrier: BarrierResult | None = None
    ingredients: tuple[str, ...] = ()


class ReportRow(_Frozen):
    candidate: str
    kind: Literal["id", "ood"]
    split_tag: str
    metric: str
    mean: float
    std: float
    n_subjects: int
    seed: int


class WorstGroupRow(_Frozen):
    candidate: str
    split_tag: str
    metric: str
    group: str
    value: float


class ConsolidationReport(_Frozen):
    schema_version: Literal[1] = 1
    parent: ParentFile
    selection: SelectionBlock
    candidates: tuple[CandidateEntry, ...]
    rows: tuple[ReportRow, ...] = ()
    worst_group: tuple[WorstGroupRow, ...] = ()
    declared: tuple[str, ...] = ()  # candidates the campaign's consolidate operations promised


class WeightChecksumMismatchError(ValueError):
    """An appended row was scored on weights other than the candidate's recorded checksum."""


REPORT_NAME = "consolidation_report.json"


def write_consolidation_report(run_dir: str | Path, report: ConsolidationReport) -> Path:
    """Write the report atomically beside the run; host-side, once per release."""
    path = Path(run_dir) / REPORT_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report.model_dump(mode="json"), indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


def load_consolidation_report(run_dir: str | Path) -> ConsolidationReport:
    """Read ``<run_dir>/consolidation_report.json``; a missing or invalid file raises.

    SPEC-LIFECYCLE-001 C6. Never soft-skips (the X9 gate reads it). Host-side, once per release.
    """
    path = Path(run_dir) / REPORT_NAME
    if not path.is_file():
        raise FileNotFoundError(f"no consolidation report at {path}")
    return ConsolidationReport.model_validate_json(path.read_text())


def consolidation_findings(
    report: ConsolidationReport, *, declared: Collection[str], min_seeds: int = MIN_SEEDS
) -> list[str]:
    """One message per defect: equal weight checksums between candidates (raw and EMA included),
    a declared candidate with neither a row nor a refusal, a winner that is not a candidate, an
    evaluated candidate without an OOD row, fewer than ``min_seeds`` seeds for a candidate.

    SPEC-LIFECYCLE-001 C6. Host-side over a few dozen rows.
    """
    findings: list[str] = []
    by_name = {c.name: c for c in report.candidates}
    by_checksum: dict[str, list[str]] = defaultdict(list)
    for c in report.candidates:
        by_checksum[c.weight_checksum].append(c.name)
    findings += [
        f"candidates {names} share weight checksum {checksum!r}"
        for checksum, names in by_checksum.items()
        if len(names) > 1
    ]
    rows: dict[str, list[ReportRow]] = defaultdict(list)
    for row in report.rows:
        rows[row.candidate].append(row)
    for name in sorted(declared):
        cand = by_name.get(name)
        if cand is None:
            findings.append(f"declared candidate {name!r} has neither a row nor a refusal")
        elif cand.status == "evaluated" and not rows[name]:
            findings.append(f"declared candidate {name!r} is evaluated but has no row")
    if report.selection.winner not in by_name:
        findings.append(f"winner {report.selection.winner!r} is not a candidate")
    for c in report.candidates:
        if c.status != "evaluated":
            continue
        if not any(r.kind == "ood" for r in rows[c.name]):
            findings.append(f"evaluated candidate {c.name!r} has no OOD row")
        seeds = len({r.seed for r in rows[c.name]})
        if seeds < min_seeds:
            findings.append(f"candidate {c.name!r} has {seeds} seed(s); {min_seeds} are required")
    return findings


def append_ood_rows(
    run_dir: str | Path, rows: tuple[ReportRow, ...], *, weight_checksums: Mapping[str, str]
) -> ConsolidationReport:
    """Append OOD rows to the report on disk; raises ``WeightChecksumMismatchError`` when
    ``weight_checksums[candidate]`` differs from the recorded ``weight_checksum``.

    SPEC-LIFECYCLE-001 C6. Host-side, once per ``campaign evaluate``.
    """
    report = load_consolidation_report(run_dir)
    recorded = {c.name: c.weight_checksum for c in report.candidates}
    for row in rows:
        if row.candidate not in recorded:
            raise KeyError(f"OOD row names candidate {row.candidate!r}; the report holds {sorted(recorded)}")
        if weight_checksums.get(row.candidate) != recorded[row.candidate]:
            raise WeightChecksumMismatchError(
                f"candidate {row.candidate!r} was scored on weights {weight_checksums.get(row.candidate)!r}; "
                f"the report recorded {recorded[row.candidate]!r}"
            )
    updated = report.model_copy(update={"rows": (*report.rows, *rows)})
    write_consolidation_report(run_dir, updated)
    return updated
