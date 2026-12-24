"""Source retention (F5) and the forgetting matrix (F12) of ``campaign evaluate`` (SPEC-LIFECYCLE-001).

Each ``adapt``-stage arm is paired with its parent (``manifest.lifecycle.parents``) on the per-slice
validation rows both scored, per ``contrast`` (the one D12 axis the rows carry) and pooled. A pair with no
common slice, a metric not loaded from rows, or a parent outside the campaign is recorded UNVERIFIED with
its reason, never filled. Cost: host-side, once per evaluate; reads every arm's checkpoint to find its
manifest, and nothing when ``evaluation.source_retention`` is absent.
"""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.reciprocal import is_reciprocal
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.orchestration.campaign_state import CampaignState
from spectramr.infrastructure.reporting.forgetting_matrix import (
    POOLED,
    PairScores,
    build_forgetting_report,
    write_forgetting_report,
)
from spectramr.infrastructure.reporting.per_slice import SlicePass, subject_values

logger = logging.getLogger(__name__)

__all__ = ["emit_forgetting_matrix"]


def _manifests(state: CampaignState) -> dict[str, Mapping[str, Any]]:
    out = {}
    for exp in state.evaluable:
        if exp.checkpoint_path and Path(exp.checkpoint_path).is_file():
            out[exp.name] = codecs.read(exp.checkpoint_path)["meta"].get("manifest") or {}
    return out


def _score(
    a: SlicePass, b: SlicePass, col_a: str, col_b: str
) -> tuple[dict[str, tuple[float, float]], dict[str, str]]:
    """``{column: (parent, adapted)}`` over the slices both scored, per contrast and pooled."""
    common = a.frame.index.intersection(b.frame.index)
    if common.empty:
        return {}, {POOLED: "the adapted arm and its parent share no scored slice"}
    contrast = common.get_level_values("contrast")
    cells: dict[str, tuple[float, float]] = {}
    why: dict[str, str] = {}
    for name, sl in [(POOLED, common)] + [
        (c, common[contrast == c]) for c in sorted(set(contrast)) if c
    ]:
        va, _ = subject_values(a, col_a, sl)
        vb, _ = subject_values(b, col_b, sl)
        subjects = va.index.intersection(vb.index)
        if subjects.empty:
            why[name] = "no subject has a finite value in both arms"
        else:
            cells[name] = (float(vb[subjects].mean()), float(va[subjects].mean()))
    return cells, why


def _pair(
    name: str,
    parent: str | None,
    note: str | None,
    metrics: list[str],
    passes: Mapping[str, SlicePass],
    columns: Mapping[tuple[str, str], str],
) -> PairScores:
    cells: dict[str, dict] = {}
    why: dict[str, dict] = {}
    for m in metrics:
        col_a, col_b = columns.get((name, m)), columns.get((parent, m))
        if note:
            why[m] = {POOLED: note}
        elif col_a is None or col_b is None:
            why[m] = {
                POOLED: f"{m!r} was not loaded from per-slice rows (not in evaluation.metrics, or no rows)"
            }
        elif is_reciprocal(col_a) or is_reciprocal(col_b):
            why[m] = {
                POOLED: f"{col_a!r} is a reciprocal metric; its direction flips on the analysis scale"
            }
        else:
            cells[m], why[m] = _score(passes[name], passes[parent], col_a, col_b)
    return PairScores(name, parent, cells, why)


def emit_forgetting_matrix(
    state: CampaignState,
    campaign: CampaignConfigSchema | None,
    passes: Mapping[str, SlicePass],
    columns: Mapping[tuple[str, str], str],
    *,
    reverse_pass: str | None,
) -> Path | None:
    """Write ``forgetting_matrix.json``; ``None`` without ``source_retention`` or without an adapt-stage arm."""
    retention = campaign.evaluation.source_retention if campaign else None
    if retention is None:
        return None
    manifests = _manifests(state)
    by_run = {m.get("run", {}).get("run_id"): n for n, m in manifests.items()}
    pairs = []
    for name, manifest in manifests.items():
        life = manifest.get("lifecycle") or {}
        if life.get("stage") != LifecycleStage.ADAPT.value:
            continue
        parents = life.get("parents") or []
        parent, note = None, None
        if len(parents) != 1:
            note = f"the checkpoint records {len(parents)} parents; retention needs exactly one"
        else:
            parent = by_run.get(parents[0]["run_id"])
            if parent is None:
                note = f"parent run {parents[0]['run_id']!r} is not an arm of this campaign"
            elif name not in passes or parent not in passes:
                note = "the adapted arm or its parent has no per-slice validation rows"
        pairs.append(_pair(name, parent, note, list(retention.metrics), passes, columns))
    if not pairs:
        return None
    report = build_forgetting_report(pairs, retention, "test" if reverse_pass else "val")
    return write_forgetting_report(state.campaign_dir, report)
