"""The forgetting matrix and the source-retention verdicts of an adaptation campaign (SPEC-LIFECYCLE-001 F12, F5).

``evaluation.source_retention`` is the one owner of the metrics and ``max_drop``. A cell is the signed
change of an adapted checkpoint's metric against its parent on one source domain, oriented so a NEGATIVE
cell is a loss; the pooled column ``all`` is the F5 verdict's input (``drop = -cell``). Both go to
``forgetting_matrix.json``. Cost: host-side, once per campaign evaluate.
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from spectramr.config.schemas.campaign_declared import SourceRetentionSchema
from spectramr.core.metrics.metric_directions import metric_higher_is_better

__all__ = [
    "FORGETTING_FILE",
    "POOLED",
    "ForgettingFinding",
    "ForgettingMatrix",
    "ForgettingReport",
    "ForgettingRow",
    "PairScores",
    "RetentionRow",
    "build_forgetting_report",
    "forgetting_findings",
    "load_forgetting_matrix",
    "signed_change",
    "write_forgetting_report",
]

FORGETTING_FILE = "forgetting_matrix.json"
POOLED = "all"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ForgettingRow(_Frozen):
    checkpoint: str
    stage: Literal["adapt"]
    cells: dict[str, float]
    parent: str | None = None
    unobtainable: dict[str, str] = {}


class ForgettingMatrix(_Frozen):
    metric: str
    source_split: str
    columns: tuple[str, ...]
    rows: tuple[ForgettingRow, ...]


class RetentionRow(_Frozen):
    """F5: one (arm, metric) verdict; ``drop`` is positive when the adapted arm is worse."""

    checkpoint: str
    parent: str | None
    metric: str
    parent_value: float | None
    value: float | None
    drop: float | None
    max_drop: float
    status: Literal["PASS", "FAIL", "UNVERIFIED"]
    reason: str | None = None


class ForgettingReport(_Frozen):
    schema_version: Literal[1] = 1
    max_drop: float
    matrices: tuple[ForgettingMatrix, ...]
    retention: tuple[RetentionRow, ...]


class ForgettingFinding(_Frozen):
    checkpoint: str
    column: str
    kind: Literal["above_max_drop", "missing_cell"]


@dataclass(frozen=True)
class PairScores:
    """One adapted checkpoint against its parent: ``cells[metric][column] = (parent, adapted)``."""

    checkpoint: str
    parent: str | None
    cells: Mapping[str, Mapping[str, tuple[float, float]]] = field(default_factory=dict)
    unobtainable: Mapping[str, Mapping[str, str]] = field(default_factory=dict)  # metric -> column -> why


def signed_change(metric: str, parent: float, adapted: float) -> float:
    """``adapted - parent``, sign-flipped when lower is better, so negative is worse."""
    return (adapted - parent) if metric_higher_is_better(metric) else (parent - adapted)


def build_forgetting_report(
    pairs: list[PairScores], retention: SourceRetentionSchema, source_split: str
) -> ForgettingReport:
    """One matrix per declared metric and one verdict row per (pair, metric)."""
    matrices, verdicts = [], []
    for metric in retention.metrics:
        extra = {c for p in pairs for c in (*p.cells.get(metric, {}), *p.unobtainable.get(metric, {}))}
        columns = (POOLED, *sorted(extra - {POOLED}))
        rows = []
        for p in pairs:
            raw = p.cells.get(metric, {})
            why = dict(p.unobtainable.get(metric, {}))
            rows.append(
                ForgettingRow(
                    checkpoint=p.checkpoint,
                    stage="adapt",
                    parent=p.parent,
                    cells={c: signed_change(metric, *v) for c, v in raw.items()},
                    unobtainable=why,
                )
            )
            verdicts.append(_verdict(p, metric, raw.get(POOLED), why.get(POOLED), retention.max_drop))
        matrices.append(
            ForgettingMatrix(
                metric=metric, source_split=source_split, columns=columns, rows=tuple(rows)
            )
        )
    return ForgettingReport(
        max_drop=retention.max_drop, matrices=tuple(matrices), retention=tuple(verdicts)
    )


def _verdict(
    p: PairScores, metric: str, pooled: tuple[float, float] | None, why: str | None, max_drop: float
) -> RetentionRow:
    if pooled is None:
        return RetentionRow(
            checkpoint=p.checkpoint, parent=p.parent, metric=metric, parent_value=None, value=None,
            drop=None, max_drop=max_drop, status="UNVERIFIED",
            reason=why or "no pooled score for this arm and its parent",
        )  # fmt: skip
    drop = -signed_change(metric, *pooled)
    return RetentionRow(
        checkpoint=p.checkpoint, parent=p.parent, metric=metric, parent_value=pooled[0],
        value=pooled[1], drop=drop, max_drop=max_drop,
        status="FAIL" if drop > max_drop else "PASS",
    )  # fmt: skip


def forgetting_findings(
    matrix: ForgettingMatrix, retention: SourceRetentionSchema
) -> list[ForgettingFinding]:
    """Every cell below ``-max_drop`` and every row lacking a cell for a declared column."""
    found = []
    for row in matrix.rows:
        for column in matrix.columns:
            if column not in row.cells:
                found.append(ForgettingFinding(checkpoint=row.checkpoint, column=column, kind="missing_cell"))
            elif row.cells[column] < -retention.max_drop:
                found.append(ForgettingFinding(checkpoint=row.checkpoint, column=column, kind="above_max_drop"))
    return found


def write_forgetting_report(campaign_dir: str | Path, report: ForgettingReport) -> Path:
    """Write ``<campaign_dir>/forgetting_matrix.json`` atomically."""
    path = Path(campaign_dir) / FORGETTING_FILE
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    os.replace(tmp, path)
    return path


def load_forgetting_matrix(campaign_dir: str | Path) -> ForgettingReport:
    """Read ``<campaign_dir>/forgetting_matrix.json``.

    Raises:
        FileNotFoundError: The file is absent. A campaign with an ``adapt`` stage never skips it.
    """
    path = Path(campaign_dir) / FORGETTING_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is absent; `spectramr campaign evaluate` writes it")
    return ForgettingReport.model_validate_json(path.read_text())
