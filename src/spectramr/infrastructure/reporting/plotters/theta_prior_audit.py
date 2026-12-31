r"""Audit of the realised theta draws against the declared prior (SPEC-LIFECYCLE-001 D10).

Per axis: the share of draws in each bin of ``theta_log.jsonl`` against the share the declared
prior assigns that bin, summed over the logged epochs (a ramp moves the prior per epoch). The
title carries the total-variation distance; draws outside the declared support are counted.
Reads the run directory (log plus the declared prior in ``resolved_config.json``) or explicit
``records`` and ``prior``; returns None when either is absent (advisory figure).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectramr.config.schemas.theta_prior import ThetaPriorConfig
from spectramr.infrastructure.physics.digital_twin.theta_log import THETA_LOG_NAME
from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.palette import SECOND, SERIES
from spectramr.infrastructure.reporting.style import column_width, save_figure, use_default_style

__all__ = ["THETA_AUDIT_FIGURE", "audit_axes", "load_prior", "load_records", "make"]

THETA_AUDIT_FIGURE = "theta_prior_audit"


def load_records(run_dir: str | Path) -> list[dict[str, Any]]:
    """The run's theta log, one dict per closed epoch; empty when the run kept none."""
    path = Path(run_dir) / THETA_LOG_NAME
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_prior(run_dir: str | Path) -> ThetaPriorConfig | None:
    """The prior the run declared, from its resolved config; None when it declared none."""
    path = Path(run_dir) / "resolved_config.json"
    if not path.is_file():
        return None
    twin = (json.loads(path.read_text(encoding="utf-8")).get("physics") or {}).get("digital_twin")
    raw = (twin or {}).get("theta_prior")
    return None if raw is None else ThetaPriorConfig.model_validate(raw)


def audit_axes(
    records: Sequence[Mapping[str, Any]], prior: ThetaPriorConfig
) -> dict[str, dict[str, Any]]:
    """Per axis the bin edges, observed and expected counts, outside-support count and TV distance."""
    by_name = {str(axis): spec for axis, spec in prior.axes.items()}
    out: dict[str, dict[str, Any]] = {}
    for name, spec in by_name.items():
        logged = [r for r in records if name in r["axes"]]
        if not logged:
            continue
        edges = np.asarray(logged[0]["axes"][name]["edges"], dtype=float)
        observed = np.zeros(len(edges) - 1)
        expected = np.zeros(len(edges) - 1)
        outside = 0
        for record in logged:
            counts = record["axes"][name]["counts"]
            observed += np.asarray(counts[1:-1], dtype=float)
            outside += int(counts[0] + counts[-1])
            expected += record["n_rows"] * np.array(
                [spec.mass(lo, hi, record["epoch"]) for lo, hi in pairwise(edges)]
            )
        total = observed.sum() + outside
        tv = 0.5 * (np.abs(observed - expected).sum() + outside) / total if total else float("nan")
        out[name] = {
            "edges": edges,
            "observed": observed,
            "expected": expected,
            "outside": outside,
            "tv": float(tv),
        }
    return out


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    run_dir: str | Path | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
    prior: ThetaPriorConfig | Mapping[str, Any] | None = None,
    formats=("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
    **_ignored,
) -> Path | None:
    if records is None and run_dir is not None:
        records = load_records(run_dir)
    if prior is None and run_dir is not None:
        prior = load_prior(run_dir)
    if not records or prior is None:
        return None
    if not isinstance(prior, ThetaPriorConfig):
        prior = ThetaPriorConfig.model_validate(prior)
    audit = audit_axes(records, prior)
    if not audit:
        return None
    use_default_style()
    ncols = min(len(audit), 3)
    nrows = -(-len(audit) // ncols)
    side = column_width("single")
    fig, axes = plt.subplots(nrows, ncols, figsize=(side * ncols, side * nrows), squeeze=False)
    for ax, (name, body) in zip(axes.flat, audit.items(), strict=False):
        edges, observed, expected = body["edges"], body["observed"], body["expected"]
        total = max(observed.sum() + body["outside"], 1.0)
        centres = 0.5 * (edges[:-1] + edges[1:])
        width = np.diff(edges)
        ax.bar(centres, observed / total, width=width, color=SERIES, alpha=0.7, label="drawn")
        ax.step(
            edges,
            np.append(expected, expected[-1]) / total,
            where="post",
            color=SECOND,
            lw=1.0,
            label="declared prior",
        )
        ax.set_title(f"{name}: TV {body['tv']:.3f}, outside {body['outside']}")
        ax.set_xlabel("multiplier")
        ax.set_ylabel("share of draws")
        ax.legend(loc="best")
    for ax in list(axes.flat)[len(audit) :]:
        ax.set_visible(False)
    fig.tight_layout()
    if metadata is not None:
        stamp_figure(fig, metadata)
    out_path = Path(out_path)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0])
    if metadata is not None and primary is not None:
        write_sidecar(primary, metadata)
    return primary
