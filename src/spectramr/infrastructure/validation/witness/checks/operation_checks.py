"""``operation_declaration_resolves``: a checkpoint-operation YAML names a registered operation and a valid block.

SPEC-LIFECYCLE-001 X3. T0, config only, scheduled on operation YAMLs alone (``kinds={"operation"}``).
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from spectramr.config.schemas.enums import ConfigKind
from spectramr.infrastructure.validation.witness.registry import (
    Applicability,
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

WITNESS_NAME = "operation_declaration_resolves"


def _first_error(exc: ValidationError) -> str:
    first = exc.errors()[0]
    return f"{first['msg']} at {first['loc']}"


def operation_declaration_findings(raw: dict[str, Any]) -> list[str]:
    """Why ``raw`` is not a runnable operation declaration; empty when it is."""
    from spectramr.config.schemas.checkpoint_op import CheckpointOpConfig
    from spectramr.infrastructure.checkpoint_ops.registry import get_checkpoint_op

    try:
        cfg = CheckpointOpConfig.model_validate(raw)
    except ValidationError as exc:
        return [f"the operation YAML does not validate: {_first_error(exc)}"]
    try:
        entry = get_checkpoint_op(cfg.operation)
    except KeyError as exc:
        return [str(exc.args[0])]
    try:
        entry.config.model_validate(cfg.block)
    except ValidationError as exc:
        return [f"block of {cfg.operation!r} does not validate: {_first_error(exc)}"]
    return []


@register_witness(
    WITNESS_NAME,
    category="lifecycle",
    stage=Stage.DECLARE,
    tiers=(Tier.T0,),
    subjects=(Subject.CONFIG,),
    class_ids=("X3",),
    applicability=Applicability(kinds=frozenset({ConfigKind.OPERATION})),
    fix_hint="Name a registered operation and give its block the keys its config schema declares.",
)
def operation_declaration_resolves(subject: WitnessSubject) -> list[WitnessVerdict]:
    findings = operation_declaration_findings(subject.raw_config)
    return [
        WitnessVerdict(
            witness_name=WITNESS_NAME,
            passed=False,
            message=message,
            severity=Severity.ERROR,
            category="lifecycle",
            stage=Stage.DECLARE,
            tier=Tier.T0,
        )
        for message in findings
    ] or [
        WitnessVerdict(
            witness_name=WITNESS_NAME, passed=True, message="operation declaration resolves"
        )
    ]
