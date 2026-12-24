"""Plotting-SSOT ratchet guard.

Figures must be produced ONLY inside ``src/spectramr/infrastructure/reporting/``
(the plotting SSOT), with one sanctioned second surface — the sim2rank
meta-evaluation figures — plus a frozen baseline of pre-existing
emitters kept out of scope by the report-only consolidation. The test fails on any
NEW figure-emitting call added elsewhere under ``src/spectramr/`` so plotting cannot
drift back out of the reporting pipeline (the ``no_new_*`` ratchet pattern).
"""

from __future__ import annotations

import re
from pathlib import Path

# Figure-emitting call sites forbidden outside the reporting SSOT. Require a
# trailing ``(`` so a docstring mentioning "savefig" is not a false positive.
# ``WRITER.write_image`` is the data layer's pixel writer, not plotly's figure export.
_EMIT = re.compile(r"\.(?:savefig|write_html)\s*\(|(?<!WRITER)\.write_image\s*\(|\bplt\.show\s*\(")

_SRC = Path("src/spectramr")
_REPORTING = _SRC / "infrastructure" / "reporting"

# Permanent exception: sim2rank meta-evaluation is a sanctioned second surface
# (``spectramr meta``, never ``spectramr report``). Dataset EDA plots live under reporting/eda.
_ALLOWED_DIRS = (_SRC / "core" / "metrics" / "meta_evaluation",)

# Frozen baseline: pre-existing emitters left out of scope by the report-only
# consolidation. New violations must NOT be added; these are migration candidates.
_BASELINE: dict[str, str] = {
    "models/analysis/operator_id_report.py":
        "operator-id figures in models/ (fold-in candidate)",
    "models/diffusion/noise_schedules.py":
        "noise-schedule viz incl. plt.show (extract candidate)",
    "application/use_cases/nr_validation/report.py":
        "NR-validation report (sim2rank orbit)",
    "infrastructure/validation/phantom_builder.py":
        "Tier-2 forward-probe debug snapshot",
}


def _is_allowed(path: Path) -> bool:
    if _REPORTING in path.parents:
        return True
    if any(d in path.parents for d in _ALLOWED_DIRS):
        return True
    try:
        rel = path.relative_to(_SRC).as_posix()
    except ValueError:
        return True
    return rel in _BASELINE


def test_no_new_plotting_outside_reporting_ssot() -> None:
    offenders: list[str] = []
    for py in _SRC.rglob("*.py"):
        if _is_allowed(py):
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        if _EMIT.search(text):
            offenders.append(py.relative_to(_SRC).as_posix())
    assert not offenders, (
        "figure-emitting call(s) found OUTSIDE the reporting SSOT — route the figure "
        "through infrastructure/reporting/plotters (register it), or, only if it is a "
        "genuinely sanctioned second surface, add it to the allowlist in this test: "
        f"{sorted(offenders)}"
    )


def test_baseline_entries_still_exist() -> None:
    # Prune a baseline entry once its emitter is migrated/removed so the ratchet
    # tightens — a stale exception would silently permit a regression.
    stale = sorted(rel for rel in _BASELINE if not (_SRC / rel).exists())
    stale += sorted(d.as_posix() for d in _ALLOWED_DIRS if not d.is_dir())
    assert not stale, f"stale SSOT-guard baseline entries (remove them): {stale}"


def test_the_detector_tells_plotly_export_from_the_pixel_writer() -> None:
    assert _EMIT.search("fig.write_image(path)")
    assert not _EMIT.search("WRITER.write_image(path, array, mode=mode)")
