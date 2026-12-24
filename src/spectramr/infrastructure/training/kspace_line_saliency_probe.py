"""One slice of the line saliency: plan the probes, run them, and lay out the CSV rows.

Shared by the single-forward recorder and the sampler recorder; each hands in a
``forward(copies, masks) -> errors`` that reconstructs and scores through its strategy.
Two host transfers per slice: the line facts (which fix the probe set) and the results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from spectramr.infrastructure.training.kspace_line_saliency import (
    REFERENCE_TOLERANCE,
    ScoreForward,
    line_facts,
    plan_probes,
    reference_facts,
    slice_line_saliency,
)
from spectramr.infrastructure.training.kspace_line_saliency_admission import (
    kspace_line_saliency_batch_admissibility,
)

__all__ = ["SliceProbe", "probe_slice"]


@dataclass
class SliceProbe:
    """What one slice produced: CSV rows, the slice summary, a refusal, the forward calls."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] | None = None
    refusal: str | None = None
    forwards: int = 0


def probe_slice(
    forward: ScoreForward,
    *,
    measurement: torch.Tensor,
    reference: torch.Tensor,
    mask: torch.Tensor,
    pe_dim: int,
    stride: int,
    chunk: int,
    cells: dict[str, Any],
    index: int,
    baseline: torch.Tensor | None = None,
) -> SliceProbe:
    """Probe every line of the stride grid of one ``(1, C, H, W)`` slice.

    ``reference`` supplies the add-one lines; where it disagrees with the measurement on
    the acquired lines (another acquisition) add-one is skipped and drop-one still runs.
    """
    facts = line_facts(mask, pe_dim)
    support, agreement = reference_facts(measurement, reference, mask, pe_dim)
    first = torch.cat(
        [
            facts.line_mask.double().reshape(1),
            agreement.double().reshape(1),
            facts.acquired.double(),
            support.double(),
        ]
    ).cpu()
    n = int(measurement.shape[pe_dim])
    verdict = kspace_line_saliency_batch_admissibility(
        mask_present=True,
        full_kspace_present=True,
        layouts_match=True,
        line_mask=bool(first[0]),
        rung_usable=True,
        deterministic=True,
        reference_matches=float(first[1]) <= REFERENCE_TOLERANCE,
    )
    if not verdict.admitted:
        return SliceProbe(refusal=f"logging.diagnostics.kspace_line_saliency: {verdict.reason}.")
    host = first[2:].tolist()
    plan = plan_probes(host[:n], host[n:], stride, add_allowed=verdict.key is None)
    probed = [line for line, mode, _ in plan if mode != "skipped"]
    lines = torch.tensor(probed, dtype=torch.long).to(measurement.device, non_blocking=True)
    result = slice_line_saliency(
        forward,
        measurement=measurement,
        full_kspace=reference,
        mask=mask,
        pe_dim=pe_dim,
        stride=stride,
        chunk=chunk,
        facts=facts,
        lines=lines,
        baseline=baseline,
    )
    out = SliceProbe(forwards=(baseline is None) + -(-len(probed) // max(1, chunk)))
    values = torch.cat([result.baseline.double().reshape(1), result.perturbed.double()])
    base, *errors = values.cpu().tolist()
    error_of = dict(zip(probed, errors, strict=True))
    for line, mode, reason in plan:
        err = error_of.get(line)
        if err is not None and math.isnan(err):
            # The reconstruction refused this copy (see the recorder's notes).
            mode, reason, err = "skipped", "reconstruction_refused", None
        delta = None if err is None else err - base
        saliency = None if delta is None else (delta if mode == "drop" else -delta)
        out.rows.append(
            {
                **cells,
                "slice": index,
                "pe_axis": pe_dim,
                "line": line,
                "line_stride": stride,
                "acquired": int(host[line]),
                "mode": mode,
                "skip_reason": reason,
                "baseline_error": base,
                "perturbed_error": err,
                "delta": delta,
                "saliency": saliency,
            }
        )
    drop = [r["saliency"] for r in out.rows if r["mode"] == "drop"]
    add = [r["saliency"] for r in out.rows if r["mode"] == "add"]
    out.summary = {
        **cells,
        "slice": index,
        "n_lines": n,
        "line_stride": stride,
        "n_probed": len(probed),
        "n_drop": len(drop),
        "n_add": len(add),
        "n_skipped": len(plan) - len(probed),
        "add_one": verdict.key or "run",
        "baseline_error": base,
        "mean_drop_saliency": sum(drop) / len(drop) if drop else float("nan"),
        "mean_add_gain": sum(add) / len(add) if add else float("nan"),
    }
    return out
