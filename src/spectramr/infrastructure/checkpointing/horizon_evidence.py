"""The one owner of "which diffusion ladder T was this checkpoint trained with".

A checkpoint written before the horizon stamp carries no T of its own. Its ``meta``
does carry ``manifest.run.config_fingerprint``, the hash of the resolved settings the run trained
under, and every launch writes those settings beside the run as
``resolved_config_run_<id>.json`` (and the overwrite-on-launch ``resolved_config.json``).
The record whose recomputed fingerprint equals the checkpoint's is the launch that wrote
it, so a later launch on another ladder that overwrote ``resolved_config.json`` cannot
be mistaken for it. No match, or no fingerprint (a converted pre-1.0 file), is no evidence.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectramr.config.schemas.optimization import OptimizationConfigSchema
from spectramr.infrastructure.checkpointing.manifest import recorded_fingerprint
from spectramr.infrastructure.logging.provenance import config_fingerprint
from spectramr.infrastructure.validation.resolved_config_artifact import (
    DECLARED_KEY,
    LR_SCHEDULE_KEY,
    RESOLVED_CONFIG_NAME,
)
from spectramr.models.generators.kspace_horizon_stamp import (
    horizon_load_scope,
    model_kwargs_horizon,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecordedHorizon:
    """The ladder a run record says its checkpoint was trained on."""

    timesteps: int
    record: Path


def settings_horizon(dump: Mapping[str, Any]) -> int | None:
    """T of a resolved settings dump: ``model_kwargs``, else ``training.diffusion.timesteps``."""
    model_kwargs = (dump.get("model") or {}).get("model_kwargs") or {}
    declared = model_kwargs_horizon(model_kwargs)
    if declared is not None:
        return declared
    diffusion = (dump.get("training") or {}).get("diffusion") or {}
    timesteps = diffusion.get("timesteps")
    return timesteps if isinstance(timesteps, int) and not isinstance(timesteps, bool) else None


def _records(checkpoint: Path) -> Iterator[Path]:
    # Training writes the records into the run directory, the checkpoint into it or checkpoints/.
    here = checkpoint.expanduser().resolve().parent
    for directory in (here, here.parent):
        yield from sorted(directory.glob("resolved_config_run_*.json"))
        yield directory / RESOLVED_CONFIG_NAME


#: Earlier schema defaults of ``lr_scheduler_strategy``: a launch hashed the default of
#: its day, so an undeclared scheduler is retried under each ("cosine" until 2026-11-18).
_HISTORICAL_SCHEDULER_DEFAULTS: tuple[str, ...] = ("cosine",)


def _hashed_dumps(payload: object) -> Iterator[dict[str, Any]]:
    """The resolved dump the launch fingerprinted, as the record may hold it.

    The raw dump, not a re-validation: a rebuild hashes today's schema defaults, so any
    field added since the launch would break the tie. Underscore keys are the artifact's
    annotations (no settings field has one). The writer replaces an undeclared
    ``lr_scheduler_strategy`` by the built scheduler after the fingerprint, so the
    schema default is tried in its place.
    """
    if not isinstance(payload, dict):
        return
    dump = {k: v for k, v in payload.items() if not str(k).startswith("_")}
    yield dump
    optimization = dump.get("optimization")
    declared = (payload.get(DECLARED_KEY) or {}).get("optimization") or {}
    if (
        LR_SCHEDULE_KEY in payload
        and isinstance(optimization, dict)
        and "lr_scheduler_strategy" not in declared
    ):
        default = OptimizationConfigSchema.model_fields["lr_scheduler_strategy"].default
        for value in (default, *_HISTORICAL_SCHEDULER_DEFAULTS):
            if optimization.get("lr_scheduler_strategy") != value:
                yield {**dump, "optimization": {**optimization, "lr_scheduler_strategy": value}}


def recorded_settings(
    checkpoint: str | Path, meta: Mapping[str, Any]
) -> tuple[dict[str, Any], Path] | None:
    """The settings ``checkpoint`` was trained with and their record, or None when none ties."""
    fingerprint = recorded_fingerprint(meta)
    if not fingerprint:
        return None
    for record in _records(Path(checkpoint)):
        try:
            payload = json.loads(record.read_text())
        except (OSError, ValueError):
            continue
        settings = next(
            (d for d in _hashed_dumps(payload) if config_fingerprint(d) == fingerprint), None
        )
        if settings is not None:
            return settings, record
    return None


def recorded_horizon(checkpoint: str | Path, meta: Mapping[str, Any]) -> RecordedHorizon | None:
    """T from the run record written with ``checkpoint``, or None when none ties to it."""
    found = recorded_settings(checkpoint, meta)
    if found is None:
        return None
    settings, record = found
    timesteps = settings_horizon(settings)
    if timesteps is None:
        return None
    logger.info("[horizon] %s was trained at T=%d (record %s)", checkpoint, timesteps, record)
    return RecordedHorizon(timesteps, record)


@contextmanager
def checkpoint_horizon_scope(
    checkpoint: str | Path, meta: Mapping[str, Any], *, resume: bool
) -> Iterator[None]:
    """Loads inside see ``checkpoint``'s recorded T; ``resume`` forbids a cross-ladder load."""
    found = recorded_horizon(checkpoint, meta)
    with horizon_load_scope(
        None if found is None else found.timesteps,
        None if found is None else str(found.record),
        resume=resume,
    ):
        yield


__all__ = [
    "RecordedHorizon",
    "checkpoint_horizon_scope",
    "recorded_horizon",
    "recorded_settings",
    "settings_horizon",
]
