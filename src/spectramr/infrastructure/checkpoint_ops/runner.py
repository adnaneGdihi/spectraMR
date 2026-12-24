"""The single construction site of checkpoint operations (SPEC-LIFECYCLE-001 X3, rule 26)."""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from spectramr.config.schemas.checkpoint_op import CheckpointOpConfig
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core import compute_device
from spectramr.infrastructure.checkpoint_ops import data_overrides
from spectramr.infrastructure.checkpoint_ops import runner_io as io
from spectramr.infrastructure.checkpoint_ops.registry import (
    CheckpointOpEntry,
    entry_for_block,
    get_checkpoint_op,
)
from spectramr.infrastructure.checkpoint_ops.stage_digest import stage_view
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.frozen_guard import refuse_noop_stage
from spectramr.infrastructure.checkpointing.migration.commit import sha256_of
from spectramr.infrastructure.validation.witness.gate import WitnessGateError, run_witnesses
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Subject,
    Tier,
    WitnessVerdict,
    get_witness_registry,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

logger = logging.getLogger(__name__)


class EvaluateMutatedModelsError(RuntimeError):
    """An ``evaluate``-stage operation returned weights that differ from its source."""


_TIERS = frozenset({Tier.T0, Tier.T1})


def _settings_witnesses(required: tuple[str, ...]) -> frozenset[str]:
    """The required witnesses that read the run's settings, so they can only run once those are loaded."""
    registry = get_witness_registry()
    return frozenset(
        n for n in required if (w := registry.get(n)) is not None and Subject.SETTINGS in w.subjects
    )


def _refuse(verdicts: list[WitnessVerdict], required: tuple[str, ...]) -> None:
    """A required witness with no verdict did not run; one that failed or errored blocks the same way."""
    seen = {v.witness_name for v in verdicts}
    unrun = [
        WitnessVerdict(n, False, f"required witness {n!r} did not run", Severity.ERROR)
        for n in required
        if n not in seen
    ]
    failed = [v for v in verdicts if v.witness_name in required and not v.passed]
    if unrun or failed:
        raise WitnessGateError([*unrun, *failed])


def _verdict_records(verdicts: list[WitnessVerdict]) -> list[dict[str, Any]]:
    return [{"witness": v.witness_name, "passed": v.passed, "message": v.message} for v in verdicts]


def _refuse_config_witnesses(raw: dict[str, Any], entry: CheckpointOpEntry) -> list[dict[str, Any]]:
    """Run the config-only witnesses; those that need settings wait for them (``_refuse_settings_witnesses``)."""
    verdicts = run_witnesses(WitnessSubject.for_ci(None, raw), tiers=_TIERS)
    has_settings = entry.needs_model or bool(entry.loaders)
    deferred = _settings_witnesses(entry.required_witnesses) if has_settings else frozenset()
    _refuse(verdicts, tuple(n for n in entry.required_witnesses if n not in deferred))
    return _verdict_records(verdicts)


def _refuse_settings_witnesses(
    raw: dict[str, Any], entry: CheckpointOpEntry, settings: Any
) -> list[dict[str, Any]]:
    """Run the required witnesses that read the settings, before the model or any loader is built."""
    names = _settings_witnesses(entry.required_witnesses) if settings is not None else frozenset()
    if not names:
        return []
    subject = WitnessSubject.for_ci(None, raw, settings=settings)
    verdicts = run_witnesses(subject, tiers=_TIERS, names=names)
    _refuse(verdicts, tuple(n for n in entry.required_witnesses if n in names))
    return _verdict_records(verdicts)


def run_operation(
    yaml_path: Path, *, sources: Sequence[Path] = (), run_dir: Path | None = None
) -> OperationResult:
    """Load ``yaml_path`` once, validate sources, build loaders and the one model, run, write.

    SPEC-LIFECYCLE-001 X3. Owns IO and the device (``core.compute_device.resolve_torch_device``).
    Every pure refusal (config, name, block, arity, config witnesses) comes before any checkpoint is read;
    the witnesses that read the settings run once those load, before the model or a loader is built.
    Refuses: an output identical to its input with no new record; an ``evaluate``-stage output
    whose weights differ from the source; a blocking witness error. Host-side once per run: each
    source is read once and the weights are swapped in place, never rebuilt. ``sources`` replace the
    YAML's (a campaign injects its ``checkpoint_from``); ``run_dir`` puts the output in
    ``<run_dir>/checkpoints/`` and is refused beside an explicit ``output:``.
    """
    raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    if sources:
        raw["sources"] = [str(s) for s in sources]
    if run_dir is not None and raw.get("output"):
        raise ValueError(f"run_dir {run_dir} and the YAML's output {raw['output']} both name the output")
    cfg = CheckpointOpConfig.model_validate(raw)
    entry = get_checkpoint_op(cfg.operation)
    block = entry.config.model_validate(cfg.block)
    entry = entry_for_block(entry, block)
    overrides = data_overrides.source_overrides(
        cfg.data, read_by_loaders={io.LOADERS[n].manifest_key for n in entry.loaders if n in io.LOADERS}
    )
    limit = getattr(entry.cls, "max_sources", None)
    if limit is not None and len(cfg.sources) > limit:
        raise ValueError(f"operation {entry.name!r} takes at most {limit} source(s); got {len(cfg.sources)}")
    witnesses = _refuse_config_witnesses(raw, entry)

    decision = compute_device.resolve_torch_device(
        cfg.device, pipeline="checkpoint_op", source="checkpoint-op yaml"
    )
    paths, states = io.read_sources(cfg.sources)
    if run_dir is not None:
        out = io.output_in_run_dir(run_dir, paths[0])
    else:
        out = cfg.output or io.default_output(paths[0], entry.name)
    if out.suffix.removeprefix(".") != states[0]["meta"]["format"] or out in paths:
        raise ValueError(f"output {out} must be a new file in the source's format ({states[0]['meta']['format']})")
    settings = io.load_settings(entry, paths[0], overrides)
    witnesses += _refuse_settings_witnesses(raw, entry, settings)
    model, loaders = io.build_model_and_loaders(entry, settings, decision.device)
    forward = io.lazy_scoring_forward(settings, model, decision.device) if entry.needs_model else None
    ctx = OperationContext(
        sources=states,
        config=block,
        loaders=loaders,
        device=decision.device,
        model=model,
        load_weights=io.weight_loader(model, states, paths),
        source_paths=paths,
        read_state=codecs.read,
        settings=settings,
        forward=forward,
    )
    result = entry.cls().run(ctx)

    before, after = stage_view(states[0]), stage_view(result.state)
    if entry.stage is LifecycleStage.EVALUATE and after.trainable != before.trainable:
        raise EvaluateMutatedModelsError(
            f"{entry.name} is an evaluate-stage operation; its output weights must equal the source's"
        )
    refuse_noop_stage(before, after, trains_nothing=True)
    digests = [sha256_of(p) for p in paths]
    final = io.stamp_output(entry, result.state, states, paths, out, digests)
    out.parent.mkdir(parents=True, exist_ok=True)
    codecs.write(out, final)
    io.publish_settings(paths[0], out)
    report = {
        "operation": entry.name,
        "stage": entry.stage.value,
        "device": decision.to_dict(),
        "sources": [{"path": str(p), "sha256": d} for p, d in zip(paths, digests, strict=True)],
        "output": {"path": str(out), "sha256": sha256_of(out)},
        "config": block.model_dump(mode="json"),
        "data": {"source": overrides, **({"chain": c} if (c := io.chain_stamps(loaders)) else {})},
        "witnesses": witnesses,
        "report": result.report.model_dump(mode="json"),
    }
    (io.output_dir(out) / io.REPORT_NAME).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    logger.info("[checkpoint-op] %s wrote %s", entry.name, out)
    return OperationResult(state=final, report=result.report)
