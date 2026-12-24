"""SPEC-LIFECYCLE-001 X4: the meta-witness ``lifecycle_witnesses_resolve``.

Checks the lifecycle declarations of the strategy an arm resolves to (one class, already imported
by the audit); the whole strategy table is walked by ``tests/architecture/test_lifecycle_stage_ratchet.py``
through the same :func:`check_lifecycle_declarations`, so an audit never imports every strategy module.
Cost class: T0, host-side, once per audit; no model, no device.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Callable, Collection, Mapping
from typing import Any

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.validation.witness.checks.lifecycle_baseline import (
    UNANNOTATED_STRATEGY_BASELINE,
)
from spectramr.infrastructure.validation.witness.gate import scheduled_witnesses
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessRegistry,
    WitnessVerdict,
    get_witness_registry,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject
from spectramr.models.capabilities import StrategyCapabilities

_ROOT_STAGES = frozenset({LifecycleStage.PRETRAIN, LifecycleStage.OBJECTIVE})
_CATEGORY = "lifecycle"


WITNESS_NAME = "lifecycle_witnesses_resolve"


def _finding(message: str, hint: str) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=WITNESS_NAME,
        passed=False,
        message=message,
        severity=Severity.ERROR,
        category=_CATEGORY,
        stage=Stage.META,
        tier=Tier.T0,
        fix_hint=hint,
    )


def _every_subject(config: dict[str, Any]) -> WitnessSubject:
    # Schedulability is judged on the config and tier alone: which surface runs is not a defect of the class.
    return WitnessSubject(
        config_path=None, raw_config=config, _factories=dict.fromkeys(Subject, _unbuilt)
    )


def _unbuilt() -> Any:
    raise AssertionError("a schedulability probe never builds a subject")


def check_lifecycle_declarations(
    classes: Mapping[str, StrategyCapabilities],
    *,
    registry: WitnessRegistry,
    config: dict[str, Any],
    probe_artifacts: Collection[str] = (),
    unannotated_baseline: Collection[str] = (),
) -> list[WitnessVerdict]:
    """Failing verdicts for ``classes`` (strategy key -> capabilities); an empty list is clean.

    SPEC-LIFECYCLE-001 X4 / X1. Fails when: a class has no ``lifecycle_stage`` and is not in
    ``unannotated_baseline``; a baseline entry naming a listed class is stale (the class is
    annotated); a required witness name is not in ``registry``; a required witness is not scheduled
    for ``config`` by ``gate.scheduled_witnesses`` ("required but unschedulable"); a required T2.5
    witness has no entry in ``probe_artifacts`` (unverified); a class whose stage is not
    pretrain/objective names no witness. T0, one pass over ``classes``.
    """
    baseline = frozenset(unannotated_baseline)
    schedulable = {
        w.name
        for w in scheduled_witnesses(
            _every_subject(config), tiers=frozenset(Tier), registry=registry
        )
    }
    findings: list[WitnessVerdict] = []
    for key, caps in classes.items():
        stage = caps.lifecycle_stage
        if stage is None and key not in baseline:
            findings.append(
                _finding(
                    f"{key} declares no lifecycle_stage and is not on the unannotated baseline.",
                    "Set StrategyCapabilities(lifecycle_stage=...) on the class.",
                )
            )
        elif stage is not None and key in baseline:
            findings.append(
                _finding(
                    f"{key} declares lifecycle_stage={stage} but is still on the unannotated baseline.",
                    "Delete its line from UNANNOTATED_STRATEGY_BASELINE (shrink-only).",
                )
            )
        if stage is not None and stage not in _ROOT_STAGES and not caps.required_witnesses:
            findings.append(
                _finding(
                    f"{key} is stage {stage} and names no required witness.",
                    "List the witnesses that verify this stage in StrategyCapabilities.required_witnesses.",
                )
            )
        for name in caps.required_witnesses:
            findings.extend(_witness_findings(key, name, registry, schedulable, probe_artifacts))
    return findings


def _witness_findings(
    key: str,
    name: str,
    registry: WitnessRegistry,
    schedulable: Collection[str],
    probe_artifacts: Collection[str],
) -> list[WitnessVerdict]:
    witness = registry.get(name)
    if witness is None:
        return [
            _finding(
                f"{key} requires witness {name!r}, which is not registered.",
                "Register it or fix the name.",
            )
        ]
    if name not in schedulable:
        return [
            _finding(
                f"{key} requires witness {name!r}, which is required but unschedulable for this config.",
                "Widen the witness's Applicability or drop it from required_witnesses.",
            )
        ]
    if (
        Tier.T2_5 in witness.tiers
        and not (witness.tiers & {Tier.T0, Tier.T1})
        and name not in probe_artifacts
    ):
        return [
            _finding(
                f"{key} requires T2.5 witness {name!r} with no probe artifact: unverified.",
                "Run the probe and record its artifact.",
            )
        ]
    return []


def check_operations_schedule_witnesses(
    required: Mapping[str, Collection[str]],
    *,
    registry: WitnessRegistry,
    schedule: Callable[[str], Collection[str]],
) -> list[WitnessVerdict]:
    """Failing verdicts for checkpoint operations (name -> ``required_witnesses``); empty is clean.

    SPEC-LIFECYCLE-001 X4. The operation half of the meta-witness: an operation names at least one
    witness, every name resolves in ``registry``, and ``schedule(name)`` (the witnesses scheduled on
    that operation's config) holds it; an operation that schedules zero witnesses is not a pass.
    T0, one pass over ``required``.
    """
    findings: list[WitnessVerdict] = []
    for name, witnesses in required.items():
        label = f"operation {name}"
        scheduled = set(schedule(name))
        if not witnesses:
            findings.append(_finding(f"{label} names no required witness.", "List the witnesses that verify it."))
        elif not scheduled:
            findings.append(
                _finding(
                    f"{label} schedules zero witnesses: nothing would check its output.",
                    "Register a witness whose Applicability(kinds) includes 'operation'.",
                )
            )
        else:
            for witness in witnesses:
                findings.extend(_witness_findings(label, witness, registry, scheduled, ()))
    return findings


def _operation_findings() -> list[WitnessVerdict]:
    from spectramr.infrastructure.checkpoint_ops.registry import CHECKPOINT_OPS

    registry = get_witness_registry()

    def schedule(name: str) -> list[str]:
        subject = _every_subject({"operation": name, "sources": []})
        return [w.name for w in scheduled_witnesses(subject, tiers=frozenset(Tier), registry=registry)]

    required = {name: entry.required_witnesses for name, entry in CHECKPOINT_OPS.items()}
    return check_operations_schedule_witnesses(required, registry=registry, schedule=schedule)


def class_key(cls: type) -> str:
    """The baseline key of a strategy class: ``module.Class``, one per class (aliases collapse)."""
    return f"{cls.__module__}.{cls.__qualname__}"


def strategy_capability_table() -> tuple[dict[str, StrategyCapabilities], list[WitnessVerdict]]:
    """Declared capabilities of every class in ``STRATEGY_CLASS_PATHS``, plus a finding per unimportable one.

    Imports every strategy module: for CI and the ratchet test, never called by an audit.
    """
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    table: dict[str, StrategyCapabilities] = {}
    broken: list[WitnessVerdict] = []
    for path in sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values())):
        module_path, name = path.rsplit(".", 1)
        try:
            cls = getattr(importlib.import_module(module_path), name)
        except (ImportError, AttributeError) as exc:
            broken.append(
                _finding(
                    f"{path}: capabilities cannot be imported ({type(exc).__name__}: {exc}).",
                    "Fix the import.",
                )
            )
            continue
        caps = getattr(cls, "capabilities", None)
        caps = caps if isinstance(caps, StrategyCapabilities) else StrategyCapabilities()
        table[class_key(cls)] = caps
    return table, broken


@register_witness(
    WITNESS_NAME,
    category=_CATEGORY,
    stage=Stage.META,
    tiers=(Tier.T0,),
    subjects=(Subject.NONE,),
    class_ids=("X4",),
    fix_hint="Fix the strategy's lifecycle declaration (stage, required witnesses).",
)
def lifecycle_witnesses_resolve(subject: WitnessSubject) -> list[WitnessVerdict]:
    """The arm's strategy declares a stage whose required witnesses exist and can be scheduled.

    SPEC-LIFECYCLE-001 X4. T0, ``Subject.NONE``. A strategy that does not resolve is the strategy
    checks' finding, not this one's, so it yields nothing here rather than crashing the audit.
    """
    from spectramr.infrastructure.training.lifecycle_stage import resolve_lifecycle_stage
    from spectramr.infrastructure.training.strategy_factory import declared_strategy_class

    operations = _operation_findings()
    try:
        cls = declared_strategy_class(subject.raw_config)
    except ConfigurationError:
        return operations
    if cls is None:
        return operations
    caps = getattr(cls, "capabilities", None)
    caps = caps if isinstance(caps, StrategyCapabilities) else StrategyCapabilities()
    stage = resolve_lifecycle_stage(cls, subject.raw_config)
    return operations + check_lifecycle_declarations(
        {class_key(cls): dataclasses.replace(caps, lifecycle_stage=stage)},
        registry=get_witness_registry(),
        config=subject.raw_config,
        unannotated_baseline=UNANNOTATED_STRATEGY_BASELINE,
    )
