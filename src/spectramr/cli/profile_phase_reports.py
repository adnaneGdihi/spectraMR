"""Render the per-phase reports of a profile, split from :mod:`spectramr.cli.profile_phases`.

:mod:`profile_phases` classifies stacks into phases; this module writes the
``phases/<phase>.json`` files and the summary that carry the result.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from spectramr.cli.profile_phases import MAX_HOTSPOTS, PHASE_MARKERS, PhaseTotals, split_stacks

logger = logging.getLogger(__name__)


def build_phase_report(phase: str, totals: PhaseTotals, *, run_cpu_share: float) -> dict[str, Any]:
    """Render one phase's findings as the dict written to ``phases/<phase>.json``.

    ``metric``/``excludes`` ride in the payload on purpose — see the module
    docstring on why a file named ``validation.json`` must say what it is not.
    """
    ranked = sorted((totals.hotspots or {}).items(), key=lambda kv: kv[1], reverse=True)
    kept = ranked[:MAX_HOTSPOTS]
    return {
        "phase": phase,
        "attribution": "call-stack membership (captures callee time)",
        "metric": "share_of_profiled_cpu (scalene cpu_samples; NOT seconds)",
        "excludes": ["memory", "gpu"],
        "note": "Memory/GPU: see scalene-profile.json. Whole run, even under --focus.",
        "marker": next(
            (
                {"file_suffix": m.file_suffix, "function": m.function}
                for m in PHASE_MARKERS
                if m.phase == phase
            ),
            None,
        ),
        "totals": {
            "cpu_share": round(totals.cpu_share, 6),
            "python_share": round(totals.python_share, 6),
            "c_share": round(totals.c_share, 6),
            "samples": totals.samples,
            "share_of_run": (round(totals.cpu_share / run_cpu_share, 6) if run_cpu_share else None),
        },
        "hotspots_truncated": len(ranked) - len(kept),
        "hotspots": [
            {
                "file": filename,
                "function": function,
                "lineno": lineno,
                "cpu_share": round(cpu, 6),
                "share_of_phase": (round(cpu / totals.cpu_share, 6) if totals.cpu_share else None),
            }
            for (filename, function, lineno), cpu in kept
        ],
    }


def write_phase_reports(profile_dir: Path, profile: dict[str, Any]) -> dict[str, Any]:
    """Write ``phases/<phase>.json`` + ``phases/summary.json``; return the record.

    The returned dict is folded into ``profile_manifest.json`` so the manifest
    always states whether the split ran and, when it did not, why.
    """
    totals = split_stacks(profile)
    if totals is None:
        logger.warning(
            "Scalene profile carries no per-sample stacks — no train/validation "
            "split written. The full profile is unaffected."
        )
        return {"status": "unavailable", "reason": "profile contains no 'stacks'"}

    run_cpu = sum(t.cpu_share for t in totals.values())
    phase_dir = profile_dir / "phases"
    phase_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, str] = {}
    for phase, phase_totals in totals.items():
        report = build_phase_report(phase, phase_totals, run_cpu_share=run_cpu)
        path = phase_dir / f"{phase}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        written[phase] = str(path)

    summary = {
        "attribution": "call-stack membership (captures callee time)",
        "metric": "share_of_profiled_cpu (scalene cpu_samples; NOT seconds)",
        "excludes": ["memory", "gpu"],
        "caveats": [
            "Child processes are not profiled: with num_workers > 0, batch "
            "preparation appears in no bucket.",
        ],
        "attributed_cpu_share": round(run_cpu, 6),
        "elapsed_time_sec": profile.get("elapsed_time_sec"),
        "phases": {
            phase: {
                "cpu_share": round(t.cpu_share, 6),
                "share_of_run": round(t.cpu_share / run_cpu, 6) if run_cpu else None,
            }
            for phase, t in totals.items()
        },
    }
    summary_path = phase_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for phase, t in totals.items():
        share = (t.cpu_share / run_cpu * 100) if run_cpu else 0.0
        logger.info("  %-11s %5.1f%% of profiled CPU", phase, share)

    # A validation bucket of exactly zero is ambiguous — validation never fired,
    # or the marker drifted after a rename. Both are real, so neither is asserted.
    if totals["validation"].cpu_share == 0.0:
        logger.warning(
            "No validation time attributed. Either validation never fired in this "
            "run, or PHASE_MARKERS drifted from the source (see profile_phases)."
        )

    return {"status": "written", "summary": str(summary_path), "reports": written}


__all__ = ["build_phase_report", "write_phase_reports"]
