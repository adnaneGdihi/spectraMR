"""The table and figure of ``spectramr stress-test``: per-patient means, paired differences and
their spread over patients. All numbers are of SIMULATED scans."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

from spectramr.data.plane.datasets._scanner_twin_ids import subject_in
from spectramr.infrastructure.reporting.style import (
    colour_for,
    column_width,
    save_figure,
    use_default_style,
)

__all__ = ["by_patient", "stress_rows", "write_stress_report"]

ZERO_FILLED = "zf_"
METHODS = ("model", "zero_filled", "sense", "sense_unregularised", "classical_fit")
#: A multi-parameter network's pass scores its classical fit beside it, as ``val_fit_<map>_error``.
_FIT = re.compile(r"^(val_)?fit_")
#: Marker by how much of a condition the arm's config says it trained on.
MARKS = {"seen": "o", "partly": "s", "unseen": "X"}


def by_patient(cases: dict[str, float]) -> dict[str, float]:
    """``{patient: mean over its cases}``."""
    groups: dict[str, list[float]] = {}
    for case, value in cases.items():
        if (patient := subject_in(case, "heldout")) is None:
            raise ValueError(f"stress-test: case {case!r} names no simulated patient")
        groups.setdefault(patient, []).append(value)
    return {k: statistics.fmean(v) for k, v in groups.items()}


def _methods(scores: dict[str, Any], metric: str) -> dict[str, dict[str, float]]:
    model = scores["model"]
    found = {"model": model.get(metric)}
    # Without a solver pass (one coil) the zero-filled row is the model pass's own input score.
    zero = scores.get("zero_filled", {}).get(metric)
    found["zero_filled"] = model.get(ZERO_FILLED + metric) if zero is None else zero
    for name in ("sense", "sense_unregularised"):
        found[name] = scores.get(name, {}).get(metric)
    found["classical_fit"] = model.get(re.sub(r"^(val_)?", r"\1fit_", metric))
    return {k: by_patient(v) for k, v in found.items() if isinstance(v, dict)}


def _paired(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, int]:
    """Mean and standard deviation over patients of ``a - b``, and the number of pairs."""
    if set(a) != set(b):
        raise ValueError(f"stress-test: patients differ between two rows: {set(a) ^ set(b)}")
    d = [a[k] - b[k] for k in sorted(a)]
    return statistics.fmean(d), statistics.stdev(d) if len(d) > 1 else math.nan, len(d)


def stress_rows(scores: dict[str, Any], metrics: list[str], reference: str) -> list[dict]:
    """One row per condition, metric and method."""
    rows = []
    for metric in metrics:
        nominal = _methods(scores[reference], metric)
        for condition, found in scores.items():
            methods = _methods(found, metric)
            for method, values in methods.items():
                spread = statistics.stdev(values.values()) if len(values) > 1 else math.nan
                row = {
                    "condition": condition,
                    "metric": metric,
                    "method": method,
                    "patients": len(values),
                    "mean": statistics.fmean(values.values()),
                    "std": spread,
                }
                if method in nominal:
                    row["vs_nominal_mean"], row["vs_nominal_std"], _ = _paired(
                        values, nominal[method]
                    )
                if method == "model":
                    for other in ("zero_filled", "sense", "classical_fit"):
                        if other in methods:
                            mean, std, _ = _paired(values, methods[other])
                            row[f"minus_{other}_mean"], row[f"minus_{other}_std"] = mean, std
                rows.append(row)
    return rows


def _metrics(scores: dict[str, Any]) -> list[str]:
    """The arm's own metrics: what the model pass scored beside ``loss``."""
    names: list[str] = []
    for found in scores.values():
        names += [
            k for k, v in found["model"].items()
            if isinstance(v, dict) and not k.startswith(ZERO_FILLED) and not _FIT.match(k) and not k.startswith(("loss", "val_loss")) and k not in names
        ]  # fmt: skip
    return names


COLUMNS = (
    "condition", "metric", "method", "patients", "mean", "std", "vs_nominal_mean",
    "vs_nominal_std", "minus_zero_filled_mean", "minus_zero_filled_std", "minus_sense_mean",
    "minus_sense_std", "minus_classical_fit_mean", "minus_classical_fit_std", "seen_field", "seen_scanner", "seen_noise", "seen_error",
    "seen_sequence", "seen_sampling", "data",
)  # fmt: skip


def _markdown(rows: list[dict], conditions: dict[str, Any]) -> str:
    def cell(v: Any) -> str:
        return f"{v:.4g}" if isinstance(v, float) else "" if v is None else str(v)

    lines = ["# Stress test on SIMULATED scans", ""]
    head = ["condition", "metric", "method", "mean", "std", "vs_nominal_mean", "minus_zero_filled_mean",
            "minus_sense_mean", "seen"]  # fmt: skip
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        flags = conditions[row["condition"]]
        marks = ",".join(k[5:] for k, v in flags.items() if k.startswith("seen_") and v)
        values = [cell(row.get(k)) for k in head[:-1]]
        lines.append("| " + " | ".join([*values, marks or "nothing"]) + " |")
    return "\n".join(lines) + "\n"


def _status(flags: dict[str, Any]) -> tuple[str, list[str]]:
    """``(seen | partly | unseen, what is new)``; the scanner preset as a whole is not a fact."""
    facts = {
        k[5:]: v for k, v in flags.items() if k.startswith("seen_") and k != "seen_scanner"
    }  # fmt: skip
    new = [k for k, v in facts.items() if not v]
    return ("seen" if not new else "unseen" if len(new) == len(facts) else "partly"), new


def _figure(rows: list[dict], conditions: dict[str, Any], metrics: list[str], out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    use_default_style()
    names = list(conditions)
    status = {n: _status(conditions[n]) for n in names}
    fig, axes = plt.subplots(
        len(metrics), 1, squeeze=False,
        figsize=(column_width("double"), 2.2 * len(metrics) + 1.0), sharex=True,
        layout="constrained",
    )  # fmt: skip
    for ax, metric in zip(axes[:, 0], metrics, strict=True):
        log = "nmse" in metric
        drawn = [
            m for m in METHODS if any(r["metric"] == metric and r["method"] == m for r in rows)
        ]
        for offset, method in enumerate(drawn):
            for row in (r for r in rows if r["metric"] == metric and r["method"] == method):
                mean, std = row["mean"], 0.0 if math.isnan(row["std"]) else row["std"]
                ax.errorbar(
                    names.index(row["condition"]) + 0.18 * (offset - (len(drawn) - 1) / 2), mean,
                    yerr=[[min(std, 0.9 * mean) if log else std], [std]],
                    fmt=MARKS[status[row["condition"]][0]], capsize=2,
                    color=colour_for(method, METHODS.index(method)), markersize=5,
                )  # fmt: skip
        if log:
            ax.set_yscale("log")
        ax.set_ylabel(f"{metric} (log)" if log else metric)
    found = [m for m in METHODS if any(r["method"] == m for r in rows)]
    keys = [
        Line2D([], [], marker="o", ls="", color=colour_for(m, METHODS.index(m)), label=m)
        for m in found
    ]  # fmt: skip
    keys += [
        Line2D([], [], marker=mark, ls="", color="grey", label=f"{name} in training")
        for name, mark in MARKS.items()
    ]  # fmt: skip
    labels = [n + (f"  (new: {', '.join(status[n][1])})" if status[n][1] else "") for n in names]
    axes[-1, 0].set_xticks(range(len(names)), labels, rotation=40, ha="right")
    title = "SIMULATED scans; mean and spread over patients"
    fig.legend(handles=keys, title=title, loc="outside upper center", ncols=3)
    save_figure(fig, out, "stress_figure", formats=("png", "pdf"), dpi=200)


def write_stress_report(
    output: Path, scores: dict[str, Any], provenance: dict[str, Any], *, reference: str
) -> dict[str, Any]:
    """``stress_table.csv`` / ``.md``, ``stress_figure.png`` and ``stress_report.json``."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metrics = _metrics(scores)
    conditions = provenance["conditions"]
    rows = stress_rows(scores, metrics, reference)
    with (output / "stress_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **conditions[row["condition"]], "data": "SIMULATED"})
    (output / "stress_table.md").write_text(_markdown(rows, conditions))
    report = {**provenance, "data": "SIMULATED", "metrics": metrics, "rows": rows, "cases": scores}
    (output / "stress_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    _figure(rows, conditions, metrics, output)
    return {"table": str(output / "stress_table.csv"), "rows": rows}
