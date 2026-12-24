"""The ``forgetting`` row of the release gate (SPEC-LIFECYCLE-001 F5, F12, G9).

The ``row_fn`` of the ``forgetting`` entry in ``release_gate.RELEASE_SPECS``. Cost: host-side, once per release, one small JSON read.
"""

import hashlib
from pathlib import Path

from pydantic import ValidationError

from spectramr.application.verify_run_checks import Row, Status
from spectramr.config.schemas.campaign_declared import SourceRetentionSchema
from spectramr.infrastructure.reporting.forgetting_matrix import (
    FORGETTING_FILE,
    forgetting_findings,
    load_forgetting_matrix,
)

__all__ = ["forgetting_row"]


def forgetting_row(campaign_dir: Path) -> Row:
    """FAIL on a failed or missing cell, UNVERIFIED on a pair that could not be scored; SKIP (with a note) when the report is absent or malformed."""
    path = Path(campaign_dir) / FORGETTING_FILE
    try:
        report = load_forgetting_matrix(campaign_dir)
    except FileNotFoundError:
        return Row("forgetting", "campaign", None, None, Status.SKIP, str(path),
                   reason=f"SKIP: no {FORGETTING_FILE}; evaluate writes it only for a campaign with source_retention and an adapt-stage arm")  # fmt: skip
    except ValidationError as exc:
        return Row("forgetting", "campaign", None, None, Status.SKIP, f"{path}#sha256={hashlib.sha256(path.read_bytes()).hexdigest()}",
                   reason=f"SKIP: malformed {FORGETTING_FILE} ({exc.error_count()} invalid field(s)); the forgetting row was not measured")  # fmt: skip
    source = f"{path}#sha256={hashlib.sha256(path.read_bytes()).hexdigest()}"
    retention = SourceRetentionSchema(
        metrics=[m.metric for m in report.matrices], max_drop=report.max_drop
    )
    red = [
        f"{m.metric}:{f.checkpoint}:{f.column}:{f.kind}"
        for m in report.matrices
        for f in forgetting_findings(m, retention)
    ]
    failed = [f"{r.metric}:{r.checkpoint}" for r in report.retention if r.status == "FAIL"]
    unverified = [
        f"{r.metric}:{r.checkpoint}" for r in report.retention if r.status == "UNVERIFIED"
    ]
    declared = f"max_drop={report.max_drop}"
    if failed:
        return Row(
            "forgetting",
            "campaign",
            declared,
            failed,
            Status.FAIL,
            source,
            reason="source drop above max_drop",
        )
    if unverified:
        return Row(
            "forgetting",
            "campaign",
            declared,
            unverified,
            Status.UNVERIFIED,
            source,
            reason="no comparable source score",
        )
    status = Status.FAIL if red else Status.PASS
    return Row("forgetting", "campaign", declared, red, status, source, reason="cell above max_drop or missing" if red else None)  # fmt: skip
