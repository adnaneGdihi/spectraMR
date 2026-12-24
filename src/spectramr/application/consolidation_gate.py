"""The ``consolidation`` row of the release gate (SPEC-LIFECYCLE-001 C6, X9).

The ``row_fn`` of the ``consolidation`` entry in ``release_gate.RELEASE_SPECS``; the schema and the
findings come from ``consolidation_report``. Cost: host-side, once per release, one small JSON read.
"""

import hashlib
from pathlib import Path

from pydantic import ValidationError

from spectramr.application.verify_run_checks import Row, Status
from spectramr.infrastructure.reporting.consolidation_report import (
    REPORT_NAME,
    consolidation_findings,
    load_consolidation_report,
)

__all__ = ["consolidation_row"]


def consolidation_row(campaign_dir: Path) -> Row:
    """FAIL on any ``consolidation_findings`` entry (shared checksums, no OOD row, too few seeds, a declared candidate missing); SKIP when absent or malformed."""
    path = Path(campaign_dir) / REPORT_NAME
    try:
        report = load_consolidation_report(campaign_dir)
    except FileNotFoundError:
        note = f"SKIP: no {REPORT_NAME} in the campaign directory (``campaign evaluate`` merges the arms' reports); the consolidation row was not measured"
        return Row("consolidation", "", path.name, None, Status.SKIP, str(path), note)
    except ValidationError as exc:
        note = f"SKIP: malformed {REPORT_NAME} ({exc.error_count()} invalid field(s)); the consolidation row was not measured"
        return Row(
            "consolidation",
            "",
            path.name,
            None,
            Status.SKIP,
            f"{path}#sha256={hashlib.sha256(path.read_bytes()).hexdigest()}",
            note,
        )
    source = f"{path}#sha256={hashlib.sha256(path.read_bytes()).hexdigest()}"
    found = consolidation_findings(report, declared=report.declared)
    status = Status.FAIL if found else Status.PASS
    return Row(
        "consolidation",
        report.selection.winner,
        path.name,
        found,
        status,
        source,
        found[0] if found else None,
    )
