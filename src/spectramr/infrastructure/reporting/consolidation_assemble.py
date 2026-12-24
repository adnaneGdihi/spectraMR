"""Assemble ``consolidation_report.json`` from a run's operation reports (SPEC-LIFECYCLE-001 C6, rev2 1.1).

The runner writes ``<run>/operations/<op>/operation_report.json``. One table keyed by the
operation's registered report type says what each consolidate-stage operation contributes;
an operation whose report type has no row raises, so a new operation cannot be dropped silently.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.metric_directions import metric_higher_is_better
from spectramr.infrastructure.checkpoint_ops import runner_io
from spectramr.infrastructure.checkpoint_ops.consolidation_reports import (
    AveragingReport,
    BarrierReport,
    FisherReport,
)
from spectramr.infrastructure.checkpoint_ops.ema_select import EmaSelectReport
from spectramr.infrastructure.checkpoint_ops.registry import get_checkpoint_op
from spectramr.infrastructure.reporting.consolidation_report import (
    CandidateEntry,
    ConsolidationReport,
    ParentFile,
    ReportRow,
    SelectionBlock,
    write_consolidation_report,
)
from spectramr.infrastructure.validation.resolved_config_artifact import (
    RESOLVED_CONFIG_FILENAME,
    recorded_run_seed,
)

OPERATIONS_DIR = "operations"


class UnassembledReportTypeError(KeyError):
    """A consolidate-stage operation registered a report type the assembler has no row for."""


@dataclass(frozen=True)
class OperationRecord:
    name: str
    report: BaseModel
    config: dict[str, Any]
    sources: tuple[dict[str, str], ...]
    seed: int


@dataclass(frozen=True)
class Contribution:
    candidates: tuple[CandidateEntry, ...] = ()
    scores: tuple[tuple[str, str, float], ...] = ()  # (candidate, metric, id score)


_EMA_NAMES = {"generator": ("raw", "generator"), "ema": ("ema", "ema")}  # report key -> (candidate, part)


def _ema_select(rec: OperationRecord) -> Contribution:
    r: EmaSelectReport = rec.report  # type: ignore[assignment]
    names = _EMA_NAMES
    cands = tuple(
        CandidateEntry(
            name=n, part=part, weight_checksum=r.weight_checksums[key], status="evaluated"
        )
        for key, (n, part) in names.items()
    )
    return Contribution(cands, tuple((names[k][0], r.metric, r.scores[k]) for k in names))


def _averaged(rec: OperationRecord) -> Contribution:
    r: AveragingReport = rec.report  # type: ignore[assignment]
    cand = CandidateEntry(
        name=rec.name, part="generator", weight_checksum=r.weight_checksum, status="evaluated",
        bn=r.norm_stats, barrier=r.barrier, ingredients=r.ingredients,
    )  # fmt: skip
    return Contribution((cand,), ((rec.name, rec.config["selection"]["metric"], r.score),))


def _diagnostic(rec: OperationRecord) -> Contribution:
    return Contribution()  # a barrier curve or a Fisher diagonal is evidence, not a candidate


#: One row per registered consolidate-stage report type.
EXTRACTORS: dict[type[BaseModel], Callable[[OperationRecord], Contribution]] = {
    EmaSelectReport: _ema_select,
    AveragingReport: _averaged,
    BarrierReport: _diagnostic,
    FisherReport: _diagnostic,
}


def declared_candidates(operation: str) -> tuple[str, ...]:
    """The candidate names a consolidate-stage operation will contribute; ``()`` for other stages and diagnostics."""
    entry = get_checkpoint_op(operation)
    if entry.stage is not LifecycleStage.CONSOLIDATE:
        return ()
    extractor = EXTRACTORS.get(entry.report)
    if extractor is None:
        raise UnassembledReportTypeError(f"operation {operation!r} reports {entry.report.__name__}; no assembler row")
    if extractor is _diagnostic:
        return ()
    return tuple(n for n, _ in _EMA_NAMES.values()) if entry.report is EmaSelectReport else (entry.name,)


def _seed_of(op_dir: Path) -> int:
    path = op_dir / RESOLVED_CONFIG_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"no {RESOLVED_CONFIG_FILENAME} in {op_dir}; the seed of this report is unknown"
        )
    seed = recorded_run_seed(path)
    if seed is None:
        raise ValueError(f"{path} declares no integer run.seed")
    return seed


def read_operation_records(run_dir: Path) -> list[OperationRecord]:
    """Every consolidate-stage ``operation_report.json`` under ``<run_dir>/operations``, by operation name."""
    records = []
    for path in sorted((run_dir / OPERATIONS_DIR).glob(f"*/{runner_io.REPORT_NAME}")):
        raw = json.loads(path.read_text())
        entry = get_checkpoint_op(raw["operation"])
        if entry.stage is not LifecycleStage.CONSOLIDATE:
            continue
        report = entry.report.model_validate(raw["report"])
        records.append(
            OperationRecord(
                entry.name, report, raw["config"], tuple(raw["sources"]), _seed_of(path.parent)
            )
        )
    return records


def _selection(scores: list[tuple[str, str, float]]) -> SelectionBlock:
    metrics = {m for _, m, _ in scores}
    if len(metrics) != 1:
        raise ValueError(
            f"candidates were scored on different metrics {sorted(metrics)}; cannot pick a winner"
        )
    metric = metrics.pop()
    mode = "max" if metric_higher_is_better(metric) else "min"
    pick = max if mode == "max" else min
    winner = pick(scores, key=lambda s: s[2])[0]
    return SelectionBlock(
        metric=metric, mode=mode, split="val", winner=winner, reason=f"best {mode} {metric}"
    )


def assemble_consolidation_report(run_dir: str | Path) -> ConsolidationReport | None:
    """Build the report from the run's operation reports, or ``None`` when it ran no consolidate operation.

    SPEC-LIFECYCLE-001 C6. OOD rows arrive later through ``append_ood_rows``. Host-side file
    reads, once per report; one run is one seed, so the seed rule stays the gate's to enforce.
    """
    run_dir = Path(run_dir)
    records = read_operation_records(run_dir)
    if not records:
        return None
    parts: list[Contribution] = []
    for rec in records:
        extractor = EXTRACTORS.get(type(rec.report))
        if extractor is None:
            raise UnassembledReportTypeError(
                f"operation {rec.name!r} reports {type(rec.report).__name__}; assembler rows: "
                f"{sorted(t.__name__ for t in EXTRACTORS)}"
            )
        parts.append(extractor(rec))
    cands = tuple(c for p in parts for c in p.candidates)
    scores = [s for p in parts for s in p.scores]
    names = [c.name for c in cands]
    if len(set(names)) != len(names):
        raise ValueError(f"two operations contribute the same candidate name: {sorted(names)}")
    seed = records[0].seed
    rows = tuple(
        ReportRow(
            candidate=n,
            kind="id",
            split_tag="val",
            metric=m,
            mean=s,
            std=0.0,
            n_subjects=0,
            seed=seed,
        )
        for n, m, s in scores
    )  # std and n_subjects: the operations record one scalar per candidate
    first = records[0].sources[0]
    report = ConsolidationReport(
        parent=ParentFile(path=first["path"], fingerprint=first["sha256"]),
        selection=_selection(scores),
        candidates=cands,
        rows=rows,
    )
    write_consolidation_report(run_dir, report)
    return report
