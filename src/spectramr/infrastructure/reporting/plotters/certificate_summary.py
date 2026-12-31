"""Certificate summary figure (R1 / R2 / R4 / R5 + V.3 badge).

Plan: TODO/backlog_ulf_radiologist_acceptance_roadmap.md §V.3.

Renders a compact regulatory-package figure: one panel each for the
empirical-coverage curve (R1), DKW slack against beta (R2), Hoeffding
recall lower-bound per pathology class (R4), the McAllester PAC-Bayes
bound (R5), the validation badge eligibility flag, and the per-gate
pass/fail strip.

Consumes ``manifest.certificates`` of a calibrated checkpoint (``certificates=``; the report
routes it from ``<run>/operations/``) or the JSON artefacts emitted by
``ConformalCalibrationStrategy`` (``certification.<letter>.output_artefact``).

Uses the shared reporting style (:mod:`infrastructure.reporting.style`)
+ metadata stamper (:mod:`infrastructure.reporting.metadata`) — the
SSOT for project-wide figure aesthetics.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure
from spectramr.infrastructure.reporting.palette import (
    BAD,
    GOOD,
    MUTED,
    REFERENCE,
    SERIES,
)
from spectramr.infrastructure.reporting.style import column_width, save_plot, use_default_style


def _safe_load(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _from_manifest(certificates: Mapping[str, Mapping]) -> dict[str, dict[str, Any] | None]:
    """Panel payloads keyed by panel title: the manifest's certificates and the badge they feed."""
    from spectramr.infrastructure.reporting.validation_badge import (
        PRODUCIBLE_GATES,
        ValidationBadge,
    )

    badge = ValidationBadge.from_manifest_certificates(certificates, PRODUCIBLE_GATES)
    return {
        "R1 — Conformal coverage": dict(certificates.get("r1_conformal") or {}) or None,
        "R2 — CHD slack": dict(certificates.get("r2_chd") or {}) or None,
        "R4 — Pathology recall": dict(certificates.get("pathology_recall") or {}) or None,
        "R5 — PAC-Bayes bound": dict(certificates.get("pac_bayes") or {}) or None,
        "V.3 — Eligibility flag": badge.to_dict(),
    }


def _bars(ax, title: str, names: list[str], values: list[float], colours: list[str]) -> None:
    ax.bar(range(len(names)), values, width=0.55, color=colours)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=0 if len(names) <= 2 else 30, ha="center" if len(names) <= 2 else "right")
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_title(title)


def _coverage(ax, p: Mapping) -> None:
    # the target is the line the bar must reach, not a second bar
    _bars(ax, "R1  Conformal coverage", ["empirical"], [p.get("empirical_coverage")], [SERIES])
    ax.axhline(1.0 - p.get("alpha", 0.1), ls="--", color=REFERENCE, lw=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("coverage (line: target)")


def _slack(ax, p: Mapping) -> None:
    _bars(ax, "R2  CHD slack", ["DKW slack"], [p.get("dkw_slack", 0)], [SERIES])
    ax.axhline(p.get("beta", 0.05), ls="--", color=REFERENCE, lw=0.8)
    ax.set_ylabel("slack (line: β)")


def _recall(ax, p: Mapping) -> None:
    per_class = p.get("per_class", {})
    bounds = [entry.get("lower_bound", 0) for entry in per_class.values()]
    _bars(ax, "R4  Pathology recall", list(per_class), bounds, [SERIES] * len(bounds))
    ax.axhline(p.get("target_recall", 0.9), ls="--", color=REFERENCE, lw=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("recall lower bound (line: target)")


def _pac_bayes(ax, p: Mapping) -> None:
    values = [p.get("empirical_loss", 0), p.get("pac_bayes_bound", 0)]
    _bars(ax, "R5  PAC-Bayes bound", ["empirical", "upper bound"], values, [SERIES, REFERENCE])
    ax.set_ylabel("loss")


def _gates(ax, p: Mapping) -> None:
    """One row per gate; the mark's shape repeats what its colour says."""
    gates = p.get("gates", {})
    for y, gate in enumerate(gates.values()):
        ok = bool(gate.get("passed", False))
        ax.plot(0, y, "o" if ok else "X", ms=6, color=GOOD if ok else BAD)
        ax.text(0.12, y, "pass" if ok else "fail", va="center")
    ax.set_yticks(range(len(gates)), [str(g).replace("_", " ") for g in gates])
    ax.set_ylim(len(gates) - 0.4, -0.6)
    ax.set_xlim(-0.2, 1)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"V.3  Badge: {'eligible' if p.get('eligible', False) else 'not eligible'}")


def render_certificate_summary(
    out_path: str | Path,
    r1_path: str | Path | None = None,
    r2_path: str | Path | None = None,
    r4_path: str | Path | None = None,
    r5_path: str | Path | None = None,
    badge_path: str | Path | None = None,
    title: str = "Regulatory certificate summary",
    formats: tuple[str, ...] | None = None,
    dpi: int = 600,
    metadata: RunMetadata | None = None,
    certificates: Mapping[str, Mapping] | None = None,
) -> Path:
    """Render one panel per computed certificate; the others are named under the figure.

    Returns the output path; a run with no certificate still gets a figure that says so.
    """
    import matplotlib.pyplot as plt

    use_default_style()

    payloads = (
        _from_manifest(certificates)
        if certificates is not None
        else {
            "R1 — Conformal coverage": _safe_load(r1_path),
            "R2 — CHD slack": _safe_load(r2_path),
            "R4 — Pathology recall": _safe_load(r4_path),
            "R5 — PAC-Bayes bound": _safe_load(r5_path),
            "V.3 — Eligibility flag": _safe_load(badge_path),
        }
    )

    draw = {
        "R1 — Conformal coverage": _coverage,
        "R2 — CHD slack": _slack,
        "R4 — Pathology recall": _recall,
        "R5 — PAC-Bayes bound": _pac_bayes,
        "V.3 — Eligibility flag": _gates,
    }
    present = [name for name in draw if payloads.get(name)]
    cols = min(3, max(1, len(present)))
    rows = max(1, -(-len(present) // cols))
    width = column_width({1: "single", 2: "onehalf"}.get(cols, "double"))
    fig, axes = plt.subplots(
        rows, cols, figsize=(width, 1.9 * rows + 0.3), squeeze=False, layout="constrained"
    )
    fig.suptitle(title)
    for ax, name in zip(axes.ravel(), present, strict=False):
        draw[name](ax, payloads[name])
    for ax in axes.ravel()[len(present) :]:
        ax.set_axis_off()
    absent = [name.split(" — ")[0] for name in draw if name not in present]
    if absent:
        # an uncomputed certificate must not look like a passed one
        fig.supxlabel("not computed: " + ", ".join(absent), fontsize="small", color=MUTED)

    if metadata is not None:
        stamp_figure(fig, metadata)
    out = Path(out_path)
    return save_plot(fig, out, formats=formats, dpi=dpi, metadata=metadata)


__all__ = ["render_certificate_summary"]
