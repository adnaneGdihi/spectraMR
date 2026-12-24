"""The release gate: one ``Row`` per required report (SPEC-LIFECYCLE-001 X9).

``release_rows`` is one pass over ``RELEASE_SPECS``; ``campaign evaluate --release`` prints the rows and exits with ``release_exit_code``. Rows reuse
``verify_run_checks.Row`` and ``Status``. Unlike ``verify_run`` (UNVERIFIED is counted, never blocking), here a FAIL or an
UNVERIFIED row blocks; a SKIP row (absent report, null field) is visible and does not. Every row cites its source artifact as ``"<path>#sha256=<hex>"`` in
``Row.source``. The report file names below are INFERRED from the lane file, not yet written
by any producer.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from spectramr.application.consolidation_gate import consolidation_row
from spectramr.application.forgetting_gate import forgetting_row
from spectramr.application.verify_run_checks import Row, Status
from spectramr.core.dispatch_snapshot import sha256_file
from spectramr.exports.bench.report import load_bench_report


class ReleaseReport(Protocol):
    """One required report: its row name, its path under the campaign directory, its row."""

    name: str
    path: str
    row_fn: Callable[[Path], Row]


@dataclass(frozen=True)
class ReportSpec:
    name: str
    path: str  # relative to the campaign directory (inferred)
    row_fn: Callable[[Path], Row]


#: The rows a release needs; a report missing for any of them is a visible SKIP.
RELEASE_ROW_NAMES: tuple[str, ...] = (
    "consolidation",
    "forgetting",
    "ood_gate",
    "seed_variance",
    "required_witnesses",
    "frozen_guard",
    "bench",
    "model_card",
)

#: Report path per row, relative to the campaign directory (INFERRED: no producer writes these yet).
RELEASE_REPORT_PATHS: dict[str, str] = {
    "consolidation": "consolidation_report.json",  # merged from the arms by campaign evaluate
    "forgetting": "forgetting_matrix.json",
    "ood_gate": "operation_report.json",
    "seed_variance": "seed_variance.json",
    "required_witnesses": "witness_verdicts.json",
    "frozen_guard": "frozen_guard_report.json",
    "bench": "bench_report.json",
    "model_card": "model_card.json",
}

#: Exit code of a blocked release (a FAIL or UNVERIFIED row).
RELEASE_BLOCKED_EXIT = 2


def bench_row(campaign_dir: Path) -> Row:
    """The edge row, read through ``load_bench_report``.

    SKIP, with the note in ``reason``, when the report is absent or a field is null (power with
    its ``power_unavailable_reason``): a gap is stated, never a pass or a block. A malformed report
    (a required key missing, unparsable JSON) is also a SKIP, its problem named in the note.
    Otherwise INFO: a CPU / ONNX Runtime report with no declared threshold, not an on-device
    measurement. Host-side, once per release.
    """
    path = Path(campaign_dir) / RELEASE_REPORT_PATHS["bench"]
    try:
        report = load_bench_report(path)
    except FileNotFoundError:
        note = f"SKIP: no {path.name} in the campaign directory; the edge row was not measured"
        return Row("bench", "", path.name, None, Status.SKIP, str(path), note)
    except ValidationError as exc:
        found = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'report'}: {e['msg']}" for e in exc.errors()[:3]
        )
        note = f"SKIP: malformed {path.name} ({found}); the edge row was not measured"
        return Row("bench", "", path.name, None, Status.SKIP, f"{path}#sha256={sha256_file(path)}", note)
    source = f"{path}#sha256={sha256_file(path)}"
    observed = {"latency_p95_ms": report.latency_p95_ms, "power_peak_w": report.power_peak_w}
    subject = f"{report.runtime}/{report.device}"
    null = [
        k for k, v in report.model_dump().items() if v is None and k != "power_unavailable_reason"
    ]
    if null:
        note = f"SKIP: null {', '.join(null)} ({report.power_unavailable_reason})"
        return Row("bench", subject, None, observed, Status.SKIP, source, note)
    return Row("bench", subject, None, observed, Status.INFO, source, "on-device not measured")


#: Appended to the SKIP note of an inferred path whose real producer writes elsewhere.
_PATH_HINTS = {
    "ood_gate": "; the runner writes <arm run dir>/operations/fit_ood_gate/operation_report.json per arm,"
    " which the real check will read (producer: #4540)",
}


def _json_row(name: str, check: Callable[[dict], tuple[Status, object, str | None]]):
    """Row builder for a JSON report: absent or malformed -> SKIP with a note, else ``check``."""

    def row_fn(campaign_dir: Path) -> Row:
        path = Path(campaign_dir) / RELEASE_REPORT_PATHS[name]
        if not path.is_file():
            note = f"SKIP: no {path.name} in the campaign directory; the {name} row was not measured"
            note += _PATH_HINTS.get(name, "")
            return Row(name, "", path.name, None, Status.SKIP, str(path), note)
        source = f"{path}#sha256={sha256_file(path)}"
        try:
            data = json.loads(path.read_text())
        except ValueError as exc:
            data = exc
        if not isinstance(data, dict):
            note = f"SKIP: malformed {path.name} (not a JSON object); the {name} row was not measured"
            return Row(name, "", path.name, None, Status.SKIP, source, note)
        status, observed, note = check(data)
        return Row(name, "", path.name, observed, status, source, note)

    return row_fn


def _present_only(data: dict) -> tuple[Status, object, str | None]:
    return Status.INFO, sorted(data), "report present; its content is not checked yet"


def _witness_check(data: dict) -> tuple[Status, object, str | None]:
    if data.get("required") is None or data.get("verdicts") is None:
        return Status.SKIP, None, "SKIP: null required/verdicts in the witness report"
    run = {v.get("name") for v in data["verdicts"]}
    unrun = [w["name"] for w in data["required"] if w["name"] not in run]
    if unrun:
        return Status.UNVERIFIED, unrun, f"required witness not run: {', '.join(unrun)}"
    return Status.PASS, len(data["required"]), None


def _defaulted_paths(node: object, prefix: str = "") -> list[str]:
    if isinstance(node, dict):
        return [p for k, v in node.items() for p in _defaulted_paths(v, f"{prefix}{k}.")]
    return [prefix.rstrip(".")] if node == "defaulted" else []


def _card_check(data: dict) -> tuple[Status, object, str | None]:
    if data.get("manifest") is None:
        return Status.SKIP, None, "SKIP: null manifest in the model card"
    bad = _defaulted_paths(data["manifest"])
    if bad:
        return Status.FAIL, bad, f"defaulted provenance field in a release candidate: {bad[0]}"
    return Status.PASS, [], None


_ROW_FNS: dict[str, Callable[[Path], Row]] = {
    "bench": bench_row,
    "forgetting": forgetting_row,
    "consolidation": consolidation_row,
}
_CHECKS = {"required_witnesses": _witness_check, "model_card": _card_check}

#: The release table: ``release_rows`` is one pass over it, ``bench`` is one entry.
RELEASE_SPECS: tuple[ReportSpec, ...] = tuple(
    ReportSpec(
        n,
        RELEASE_REPORT_PATHS[n],
        _ROW_FNS.get(n) or _json_row(n, _CHECKS.get(n, _present_only)),
    )
    for n in RELEASE_ROW_NAMES
)


def release_rows(campaign_dir: Path) -> list[Row]:
    """One row per ``RELEASE_SPECS`` entry; an absent or malformed report is a visible SKIP.

    Host-side, once per release, reads small JSON files (not measured).
    """
    return [spec.row_fn(Path(campaign_dir)) for spec in RELEASE_SPECS]


def release_exit_code(rows: list[Row]) -> int:
    """``RELEASE_BLOCKED_EXIT`` when any row is FAIL or UNVERIFIED; SKIP rows alone give 0."""
    blocked = {Status.FAIL, Status.UNVERIFIED}
    return RELEASE_BLOCKED_EXIT if any(r.status in blocked for r in rows) else 0


__all__ = [
    "RELEASE_BLOCKED_EXIT",
    "RELEASE_REPORT_PATHS",
    "RELEASE_ROW_NAMES",
    "RELEASE_SPECS",
    "ReleaseReport",
    "ReportSpec",
    "bench_row",
    "release_exit_code",
    "release_rows",
]
