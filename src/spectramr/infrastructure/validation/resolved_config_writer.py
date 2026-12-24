"""Write the resolved-config artifact (and the failure sentinel) into a run directory.

Split out of :mod:`spectramr.infrastructure.validation.resolved_config_artifact`, which
keeps the artifact's definition and payload builder.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from spectramr.infrastructure.validation.resolved_config_artifact import (
    FAILURE_SENTINEL_NAME,
    RESOLVED_CONFIG_NAME,
    build_resolved_config_payload,
    resolved_config_run_name,
)

logger = logging.getLogger(__name__)

__all__ = ["write_ledger_failure_sentinel", "write_resolved_config"]


def write_resolved_config(
    directory: str | Path,
    settings: Any,
    *,
    run_id: str | None = None,
    health_report: Any = None,
    ledger_source: str = "resolved_config_artifact",
) -> Path:
    """Write the artifact into ``directory`` and return the canonical path.

    Raises on failure. Callers that must never die from a stamping hiccup (the
    training pipeline) catch it and fall back to
    :func:`write_ledger_failure_sentinel`; callers that should fail loudly (the
    audit) let it propagate.

    When ``run_id`` is known the payload lands a second time under
    :func:`resolved_config_run_name`. The canonical name is overwrite-on-launch,
    so relaunching an arm into the same directory destroys the record of which
    config produced the artifacts already sitting there -- the failure #1299
    fixed for ``provenance.json`` and the debug snapshots, which left the config
    artifact behind. It is the same defect with the same blast radius:
    ``reporting/cohort_ablation.py`` pairs ``resolved_config.json`` with
    ``logs/validation_metrics.csv``, and after a relaunch those two describe
    different runs while reading as one. Measured on
    ``experiment_11_attention_none``, which holds three runs' artifacts and one
    config: a 40-iteration smoke config paired against a 4000-step run's metrics
    (#1379).

    Additive, not a rename: the canonical name keeps working for every existing
    reader and the copy costs a few KB. No rank gating here, unlike the
    ``provenance_run_*`` writer it mirrors -- the training call site is already
    ``_is_rank_zero``-gated and the audit path passes no ``run_id``, so this is a
    no-op by construction on every caller that must not fan out.
    """
    out = Path(directory) / RESOLVED_CONFIG_NAME
    payload = build_resolved_config_payload(
        settings,
        run_id=run_id,
        health_report=health_report,
        ledger_source=ledger_source,
    )
    # Serialized once and written twice: two ``json.dumps`` calls could diverge
    # on a value whose repr is not stable, and a run-id copy that differs from
    # the canonical file would be worse than no copy at all.
    rendered = json.dumps(payload, indent=2, default=str)
    out.write_text(rendered)
    if run_id:
        (Path(directory) / resolved_config_run_name(run_id)).write_text(rendered)
    return out


def write_ledger_failure_sentinel(directory: str | Path, exc: BaseException) -> Path | None:
    """Turn a failed artifact write into a disk artifact, not just a log line.

    Soft-failing the stamp is right, since a diagnostic must never kill GPU work,
    but soft-failing *silently* would reproduce the exact class this artifact
    exists to detect. ``SPECTRAMR_LEDGER_STRICT`` escalates to an abort for CI and
    cluster-audit contexts that want "a run without a ledger did not happen".
    """
    import traceback

    from spectramr.core.execution_ledger import ExecutionLedger

    if ExecutionLedger.strict():
        raise RuntimeError(
            f"resolved-config write failed and SPECTRAMR_LEDGER_STRICT is set: {exc}"
        ) from exc
    try:
        ledger = ExecutionLedger.current()
        out = Path(directory) / FAILURE_SENTINEL_NAME
        out.write_text(
            json.dumps(
                {
                    "write_status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "substitutions": (
                        [s.to_dict() for s in ledger.substitutions] if ledger else []
                    ),
                },
                indent=2,
                default=str,
            )
        )
        return out
    except Exception:  # pragma: no cover - last resort
        logger.error("could not write the resolved-config failure sentinel")
        return None
