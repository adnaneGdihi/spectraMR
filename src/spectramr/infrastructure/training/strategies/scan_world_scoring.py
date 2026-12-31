"""How well a scan world model answers in each direction; every answer is the centre of its
distribution, from blocks that hold no part of the truth it is scored against."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.metrics.outcome import NotApplicableReason, NotApplicableSample
from spectramr.core.metrics.registry import shared_metric
from spectramr.core.scan_blocks import BLOCKS, DIRECTIONS
from spectramr.models.losses.elementary import shared_loss

from .multi_param_terms import log_error

__all__ = ["SCORES", "score_directions"]

_MAPS = ("t1", "t2", "pd", "adc")
SCORES = frozenset(
    {"val_forward_nmse", "val_next_scan_nmse", "val_settings_error", "val_motion_error"}
    | {"val_fault_accuracy", "val_fault_strength_error"}
    | {f"val_{name}_error" for name in _MAPS}
)
#: What the forward direction reads before the scan, and what is asked of the scans alone.
_PHYSICS = [n for names in DIRECTIONS["forward"].stages[:2] for n in names]
_CAUSES = DIRECTIONS["forward"].stages[1]
_ABSENT = NotApplicableSample(NotApplicableReason.NO_GROUND_TRUTH_IN_BATCH)


def _mean(value: torch.Tensor, known: torch.Tensor) -> torch.Tensor | NotApplicableSample:
    """The mean over what is known; a batch without the truth has no score (a host read, in
    validation only)."""
    return shared_loss("weighted_residual_mean")(value, known) if bool(known.any()) else _ABSENT


def _balanced(right: torch.Tensor, present: torch.Tensor, known: torch.Tensor) -> Any:
    """The mean of the share right where a fault is there and where it is not, over the faults of a scan
    that some items of the batch have and others lack: an answer that is the same for all gets 0.5."""
    there, away = known * present, known * (1.0 - present)
    counts = there.sum(0), away.sum(0)
    varied = ((counts[0] > 0) & (counts[1] > 0)).to(right.dtype)
    shares = [(right * part).sum(0) / n.clamp_min(1.0) for part, n in zip((there, away), counts, strict=True)]
    return _mean((shares[0] + shares[1]) / 2.0, varied)


def _nmse(found: torch.Tensor, scan: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
    return shared_metric("nmse", scan.device)((found * held).flatten(1), (scan * held).flatten(1))


def score_directions(
    model: Any, blocks: Mapping[str, Any]
) -> dict[str, torch.Tensor | NotApplicableSample]:
    """``val_forward_nmse``: the scan from the physics; ``val_next_scan_nmse``: the last scan from the
    others and all settings. From the scans alone: ``val_settings_error``, ``val_motion_error``,
    ``val_fault_accuracy`` (:func:`_balanced`) and ``val_fault_strength_error`` of the faults that are
    there, in units of ``FAULTS``. From scans and settings: ``val_<map>_error``, the mean absolute
    difference of the logarithms, as the mapping strategies report it."""
    out: dict[str, torch.Tensor | NotApplicableSample] = {}
    scan, held = blocks["scan"]

    def answer_to(given: Mapping[str, Any], ask: list[str]) -> dict[str, dict[str, torch.Tensor]]:
        return model(scan.squeeze(2), blocks=given, ask=ask)

    if given := {name: blocks[name] for name in _PHYSICS if name in blocks}:
        found = answer_to(given, ["scan"])["scan"]["value"]
        out["val_forward_nmse"] = _nmse(found, scan, held)
    if "settings" in blocks and (last := scan.shape[1] - 1):
        given = {name: blocks[name] for name in ("settings", "scan")}
        found = model(scan.squeeze(2), blocks=given, ask=[("scan", last)])["scan"]["value"]
        out["val_next_scan_nmse"] = _nmse(found, scan[:, last:], held[:, last:])
    inverse = [name for name in _CAUSES if name in blocks]
    answers = answer_to({"scan": blocks["scan"]}, inverse) if inverse else {}
    for name, answer in answers.items():
        value, known = blocks[name]
        if name == "faults":
            present = (value > 0).to(value.dtype)
            right = ((answer["logits"] > 0) == (value > 0)).to(value.dtype)
            out["val_fault_accuracy"] = _balanced(right, present, known)
            wrong = (answer["mean"] - BLOCKS[name].encode(value)).abs()
            out["val_fault_strength_error"] = _mean(wrong, known * present)
        else:
            code = BLOCKS[name].encode
            out[f"val_{name}_error"] = _mean((code(answer["value"]) - code(value)).abs(), known)
    if "object" in blocks:
        images = {name: blocks[name] for name in ("settings", "scan") if name in blocks}
        found = answer_to(images, ["object"])["object"]["value"]
        value, known = blocks["object"]
        for i, name in enumerate(_MAPS):
            some = known[:, :, i]
            wrong = log_error(found[:, :, i], value[:, :, i], name, some)
            out[f"val_{name}_error"] = wrong if bool(some.any()) else _ABSENT
    return out
