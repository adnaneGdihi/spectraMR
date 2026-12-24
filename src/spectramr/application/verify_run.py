"""``spectramr verify-run``: what a run declared against what it built and computed at step 0.

Reads three artifacts of one run directory and builds no model: ``resolved_config.json``
(the declared side, through its ``_facts`` block or, failing that, ``extract_facts`` over
the rebuilt settings), the step-0 trace (the observed side) and ``provenance.json``
(paradigm and the held-out plan). Each comparison is a row; a fact neither side can
state is ``unverified``, never ``pass``. The arm's ``PLAN.bend`` is checked too, one row
per declared intent, and reads ``proven``, ``partial`` (some intent unverified, as when
``bend`` is not installed) or ``failed``. Exit 0 when no row fails, 1 on any ``fail``,
2 when there is no usable trace, the prover ran but could not decide, or the plan is
``partial`` under ``strict``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from spectramr.application.verify_run_checks import (
    ABSENT,
    Row,
    RunArtifactError,
    Status,
    training_rows,
)
from spectramr.application.verify_run_plan import plan_check
from spectramr.application.verify_run_validation import validation_rows

__all__ = [
    "FactView",
    "RunArtifactError",
    "VerifyReport",
    "render_table",
    "select_trace",
    "verify_run",
]

RESOLVED_CONFIG = "resolved_config.json"
PROVENANCE = "provenance.json"
_RESUME = re.compile(r"^step0_trace\.resume_(\d+)\.json$")

#: Where each fact sits in ``_facts`` (as a dict) or on ``ArmFacts`` (as attributes). The
#: model and domain paths assume the Part B A2/A3 field names; until those land they are
#: absent, and the rows that need them are unverified.
FACT_PATHS: dict[str, tuple[str, str]] = {
    "strategy_class": ("strategy", "resolved"),
    "model_class": ("model", "factory_class"),
    "output_domain": ("domain", "output_domain"),
    "spatial_rank": ("domain", "spatial_rank"),
    "paradigm": ("domain", "paradigm"),
    "loss_entries": ("losses", "entries"),
    "loss_inline": ("losses", "inline"),
    "metrics_selected": ("metrics", "selected"),
}


def _strs(v: Any) -> bool:
    return isinstance(v, list | tuple | set | frozenset) and all(isinstance(x, str) for x in v)


def _entry(e: Any) -> bool:
    return (
        isinstance(e, list | tuple)
        and len(e) == 5
        and all(isinstance(x, str) for x in e[:3])
        and isinstance(e[3], bool)
        and e[4] in (True, False, None)
    )


#: The shape each fact must have; anything else is unrecognised and read as absent.
_SHAPES: dict[str, Callable[[Any], bool]] = {
    "strategy_class": lambda v: v is None or isinstance(v, str),
    "model_class": lambda v: v is None or isinstance(v, str | type),
    "output_domain": lambda v: v is None or isinstance(v, str) or _strs(v),
    "spatial_rank": lambda v: v is None or (isinstance(v, int) and not isinstance(v, bool)),
    "paradigm": lambda v: v is None or isinstance(v, str),
    "loss_entries": lambda v: isinstance(v, list | tuple) and all(_entry(e) for e in v),
    "loss_inline": _strs,
    "metrics_selected": lambda v: v is None or (isinstance(v, list | tuple) and _strs(v)),
}


def _lookup(obj: Any, path: tuple[str, ...]) -> Any:
    for part in path:
        obj = obj.get(part, ABSENT) if isinstance(obj, dict) else getattr(obj, part, ABSENT)
        if obj is ABSENT:
            return ABSENT
    return obj


class FactView:
    """The declared facts, from ``_facts`` first and from recomputed ``ArmFacts`` second."""

    def __init__(self, payload_facts: Any, recompute: Callable[[], Any]) -> None:
        self._payload = payload_facts if isinstance(payload_facts, dict) else None
        self._shape_note = (
            None
            if payload_facts is None or self._payload is not None
            else f"_facts is a {type(payload_facts).__name__}, not a mapping"
        )
        self._recompute = recompute
        self._arm: Any = ABSENT
        self.recompute_error: str | None = None

    @property
    def computed_arm(self) -> Any:
        """The ``ArmFacts`` already recomputed for some row, else ``None``; never forces one."""
        return None if self._arm is ABSENT else self._arm

    @property
    def arm_facts(self) -> Any:
        """The recomputed ``ArmFacts``, or ``None`` when the settings could not be rebuilt."""
        if self._arm is ABSENT:
            try:
                self._arm = self._recompute()
            except Exception as exc:  # reported on every row that needed it
                self._arm = None
                self.recompute_error = f"{type(exc).__name__}: {exc}"
        return self._arm

    def get(self, name: str) -> tuple[Any, str]:
        """``(value, source)``; ``(ABSENT, why)`` when neither source states the fact."""
        path, shape = FACT_PATHS[name], _SHAPES[name]
        why = [self._shape_note] if self._shape_note else []
        sources = [("_facts", lambda: self._payload), ("recomputed", lambda: self.arm_facts)]
        for label, get_source in sources:
            source = get_source()
            value = ABSENT if source is None else _lookup(source, path)
            if value is ABSENT:
                continue
            if shape(value):
                return value, label
            why.append(f"{label} {'.'.join(path)} has an unrecognised shape ({value!r:.60})")
        arm = self.computed_arm
        if arm is None:
            why.append(f"facts could not be recomputed ({self.recompute_error})")
        else:
            why.append(f"no {'.'.join(path)} fact in _facts or ArmFacts")
        return ABSENT, "; ".join(why)


@dataclass
class VerifyReport:
    run_dir: str
    trace_path: str | None
    exit_code: int
    message: str
    rows: list[Row] = field(default_factory=list)
    plan_bend: str | None = None
    plan_unverified: tuple[str, ...] = ()
    plan_verdict: str | None = None
    notice: str | None = None

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["rows"] = [{**asdict(r), "status": str(r.status)} for r in self.rows]
        return out


def select_trace(run_dir: Path) -> Path | None:
    """The trace of the run's latest segment: the highest-start resume, else the first."""
    resumes = [
        (int(m.group(1)), p)
        for p in run_dir.glob("step0_trace.resume_*.json")
        if (m := _RESUME.match(p.name))
    ]
    if resumes:
        return max(resumes)[1]
    first = run_dir / "step0_trace.json"
    return first if first.is_file() else None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RunArtifactError(f"{path} is unreadable: {exc}") from exc


def _recompute_from(resolved: Path) -> Callable[[], Any]:
    def run() -> Any:
        from spectramr.infrastructure.validation.plan_facts import extract_facts
        from spectramr.infrastructure.validation.resolved_config_rebuild import (
            settings_from_resolved_config,
        )

        if not resolved.is_file():
            raise FileNotFoundError(f"{resolved} is missing")
        return extract_facts(settings_from_resolved_config(resolved))

    return run


def _trace_refusal(trace: Any) -> str | None:
    from spectramr.infrastructure.training.step0_trace import SCHEMA_VERSION

    if not isinstance(trace, dict):
        return "the trace is not a JSON object"
    if trace.get("schema_version") != SCHEMA_VERSION:
        return f"trace schema_version {trace.get('schema_version')!r}, expected {SCHEMA_VERSION}"
    if trace.get("status") == "recorder_error":
        return f"the recorder failed: {trace.get('errors')}"
    train = trace.get("train")
    if not isinstance(train, dict):
        return "the trace holds no training step"
    if train.get("status") == "recorder_error":
        return "the recorder failed on the training step"
    from spectramr.data.layout_check_session import strict_refusal

    return strict_refusal(trace)


def verify_run(
    run_dir: Path, trace_path: Path | None = None, *, strict: bool = False
) -> VerifyReport:
    """Compare one run directory's declared facts with its step-0 trace.

    ``strict`` makes a ``partial`` plan exit 2; without it the plan is reported loudly.
    """
    run_dir = Path(run_dir)
    trace_path = trace_path or select_trace(run_dir)
    if trace_path is None or not trace_path.is_file():
        return VerifyReport(str(run_dir), None, 2, f"no step-0 trace in {run_dir}")
    try:
        trace = _read_json(trace_path)
        refusal = _trace_refusal(trace)
    except RunArtifactError as exc:
        refusal = str(exc)
    if refusal is not None:
        return VerifyReport(str(run_dir), str(trace_path), 2, refusal)

    resolved = run_dir / RESOLVED_CONFIG
    prov_path = run_dir / PROVENANCE
    try:
        payload = _read_json(resolved) if resolved.is_file() else {}
        facts = FactView(
            payload.get("_facts") if isinstance(payload, dict) else None,
            _recompute_from(resolved),
        )
        provenance = _read_json(prov_path) if prov_path.is_file() else None
        validation = trace.get("validation") or {"status": "not_run"}
        rows = [
            *training_rows(facts, trace["train"], provenance),
            *validation_rows(facts, validation, provenance),
        ]
    except RunArtifactError as exc:
        return VerifyReport(str(run_dir), str(trace_path), 2, str(exc))
    plan = plan_check(facts.arm_facts, facts.recompute_error)
    rows.extend(plan.rows)
    failed = [r for r in rows if r.status is Status.FAIL]
    unverified = sum(r.status is Status.UNVERIFIED for r in rows)
    message = f"{len(failed)} fail, {unverified} unverified, {len(rows)} checks"
    # A refuted intent is a disagreement (1); a prover that ran and could not decide is not (2).
    partial = strict and plan.verdict == "partial"
    exit_code = 1 if failed else 2 if plan.prover_error or partial else 0
    if plan.prover_error and not failed:
        message += f"; PLAN.bend was not checked: {plan.prover_error}"
    message += f"; PLAN.bend {plan.verdict}" + (" (strict)" if partial else "")
    return VerifyReport(
        str(run_dir),
        str(trace_path),
        exit_code,
        message,
        rows,
        plan_bend=plan.text,
        plan_unverified=plan.unverified,
        plan_verdict=plan.verdict,
        notice=plan.notice,
    )


_COLUMNS = ("check", "subject", "declared", "observed", "status", "source", "reason")


def render_table(report: VerifyReport, width: int = 48) -> str:
    """A fixed-width table of the rows, then the verdict line."""

    def cell(column: str, v: Any) -> str:
        text = "" if v is None else str(v)
        if len(text) <= width:
            return text
        # Dotted class names differ in their tail; reasons in their head.
        tail = column in ("declared", "observed")
        return "..." + text[3 - width :] if tail else text[: width - 3] + "..."

    lines = [f"run:   {report.run_dir}", f"trace: {report.trace_path}"]
    grid = [list(_COLUMNS)] + [[cell(c, getattr(r, c)) for c in _COLUMNS] for r in report.rows]
    if report.rows:
        sizes = [max(len(row[i]) for row in grid) for i in range(len(_COLUMNS))]
        for row in grid:
            lines.append("  ".join(v.ljust(s) for v, s in zip(row, sizes, strict=True)).rstrip())
    if report.notice:
        lines.append(report.notice)
    lines.append(f"exit {report.exit_code}: {report.message}")
    return "\n".join(lines)
