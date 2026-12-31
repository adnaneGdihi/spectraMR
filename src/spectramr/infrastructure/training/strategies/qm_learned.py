"""The learned steps of a quality-matching chain: built once, and never run on their own people."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any

import torch

from spectramr.infrastructure.checkpointing.frozen import TrainingPeopleOverlapError
from spectramr.infrastructure.physics.mixed_chain import MixedChain
from spectramr.infrastructure.training.learned_step import LearnedStep, build_learned_step

from .qm_selection import ABSOLUTE_PATH_KEYS, manifest_records

logger = logging.getLogger(__name__)

__all__ = [
    "chain_document",
    "chain_entries",
    "people_of",
    "refuse_training_people",
    "synthesis_stamp",
]


def chain_entries(
    axes: Sequence[Any], device: torch.device, contrast: str | None = None
) -> list[str | LearnedStep]:
    """The declared entries with every ``LearnedStepConfig`` built on ``device``.

    ``contrast``, the one the cohorts are restricted to, must be the one a step was trained on.
    """
    entries = [a if isinstance(a, str) else build_learned_step(a, device) for a in axes]
    for step in entries:
        if not isinstance(step, LearnedStep):
            continue
        if contrast is not None:
            step.refuse_use(contrast=contrast)
        if step.frozen.people is None:
            logger.warning(
                "learned step %s: training people unknown, so an overlap with the people it is "
                "used on cannot be excluded",
                step.config.model,
            )
    return entries


def refuse_training_people(
    entries: Sequence[str | LearnedStep],
    paths: Sequence[Sequence[str] | None],
    manifests: Iterable[str | None],
) -> None:
    """Raise when a step was trained on a person among ``paths`` (looked up in ``manifests``).

    A ``None`` group means volumes that came without a manifest, whose people nobody can name.
    """
    steps = [e for e in entries if isinstance(e, LearnedStep) and e.frozen.people is not None]
    if not steps:
        return
    people = people_of(paths, manifests)
    for step in steps:
        step.refuse_people(people, use="used or scored")


def people_of(paths: Sequence[Sequence[str] | None], manifests: Iterable[str | None]) -> list[str]:
    """The ``subject_id`` of every volume in ``paths``; raise where one cannot be named."""
    person: dict[str, str] = {}
    for manifest in manifests:
        for record in manifest_records(manifest) if manifest else ():
            if record.get("subject_id") is not None:
                for key in (*ABSOLUTE_PATH_KEYS, "target_path"):
                    if record.get(key):
                        person[str(record[key])] = str(record["subject_id"])
    if any(group is None for group in paths):
        raise TrainingPeopleOverlapError(
            "the volumes of this chain come without a manifest, so the training people of its "
            "learned step cannot be checked against them"
        )
    used = [p for group in paths if group is not None for p in group]
    if nameless := [p for p in used if p not in person]:
        raise TrainingPeopleOverlapError(
            f"{len(nameless)} volume(s) have no subject_id in their manifest, so the training "
            f"people of the learned step cannot be checked against them: {nameless[:2]}"
        )
    return sorted({person[p] for p in used})


def chain_document(chain: Any) -> dict[str, Any]:
    """``chain`` and ``digital_twin`` of the calibration artifact."""
    if isinstance(chain, MixedChain):
        # The digital twin replays physics axes only, so a chain with a network has no replay block.
        return {"chain": chain.describe(), "digital_twin": None, "status": "SIMULATED"}
    return {
        "chain": [{"axis": link.axis, "theta": float(link.theta)} for link in chain.links],
        "digital_twin": chain.to_digital_twin_config(),
    }


def synthesis_stamp(chain: Any) -> dict[str, Any]:
    """The learned steps behind synthesised pairs; empty for a physics chain."""
    if not isinstance(chain, MixedChain):
        return {}
    return {"status": "SIMULATED", "learned_steps": [s.stamp() for s in chain.steps]}
