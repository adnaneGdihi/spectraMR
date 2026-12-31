"""An analysis checked and ordered: every name, option and kind resolved before a voxel is read."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from spectramr.config.io import load_yaml_strict
from spectramr.config.schemas.analysis import AnalysisConfig, AnalysisFile, AnalysisStep
from spectramr.core.native_extension import extension_submodule
from spectramr.data.analysis import get_kind
from spectramr.infrastructure.analysis.registry import (
    AnalysisOptions,
    AnalysisStepEntry,
    Port,
    get_analysis,
)

__all__ = ["AnalysisConfigError", "Plan", "PlannedStep", "load_plan", "plan_analysis"]


class AnalysisConfigError(ValueError):
    """The declared analysis cannot run."""


@dataclass(frozen=True)
class PlannedStep:
    """``reads`` maps each given port to its references, ``writes`` each output to its kind."""

    key: str
    entry: AnalysisStepEntry
    options: AnalysisOptions
    reads: Mapping[str, tuple[str, ...]]
    writes: Mapping[str, str]
    write: bool
    #: Outputs that keep the kind and the timing of what a port was given, to that reference.
    follows: Mapping[str, str]
    #: References that no later step reads.
    frees: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    config: AnalysisConfig
    steps: tuple[PlannedStep, ...]
    #: Every reference to the one it has its timing from: itself, or the start of its chain.
    sources: Mapping[str, str]


def _said(exc: ValidationError) -> str:
    lines = [f"{'.'.join(map(str, e['loc'])) or 'options'}: {e['msg']}" for e in exc.errors()]
    return "; ".join(lines)


def _options(step: AnalysisStep, entry: AnalysisStepEntry) -> AnalysisOptions:
    try:
        return entry.options.model_validate(step.options)
    except ValidationError as exc:
        raise AnalysisConfigError(
            f"options of {entry.name!r}: {_said(exc)}. "
            f"It takes {sorted(entry.options.model_fields)}."
        ) from None


def _refs(step: AnalysisStep, port: Port, given: Any, kinds: Mapping[str, str]) -> tuple[str, ...]:
    refs = (given,) if isinstance(given, str) else tuple(given)
    if not refs or (len(refs) > 1 and not port.many):
        wanted = "at least one value" if port.many else "one value"
        raise AnalysisConfigError(f"port {port.name!r} takes {wanted}, got {len(refs)}")
    for ref in refs:
        if ref not in kinds:
            raise AnalysisConfigError(
                f"port {port.name!r} reads {ref!r}, which no input or earlier step gives; "
                f"there are {sorted(kinds)}"
            )
        if kinds[ref] not in port.kinds:
            raise AnalysisConfigError(
                f"port {port.name!r} takes {' or '.join(port.kinds)}, but {ref!r} is a {kinds[ref]}"
            )
    return refs


def _plan_step(step: AnalysisStep, kinds: Mapping[str, str], config: AnalysisConfig) -> PlannedStep:
    entry = get_analysis(step.name)
    options = _options(step, entry)
    if unknown := sorted(set(step.reads) - set(entry.ports)):
        raise AnalysisConfigError(f"no port {unknown}; {entry.name!r} reads {sorted(entry.ports)}")
    needed = {p.name for p in entry.ports.values() if not p.optional}
    if missing := sorted(needed - set(step.reads)):
        raise AnalysisConfigError(f"{entry.name!r} also needs {missing}")
    reads = {k: _refs(step, entry.ports[k], v, kinds) for k, v in step.reads.items()}
    for port, refs in reads.items():
        if not entry.ports[port].many and any(
            r in config.inputs and config.inputs[r].paths for r in refs
        ):
            raise AnalysisConfigError(f"port {port!r} takes one value, {refs[0]!r} lists paths")
    if entry.rule is not None:
        entry.rule(options, reads.keys())
    writes, follows = {}, {}
    for name, declared in entry.outputs(options).items():
        port = declared.removeprefix("same:")
        if port != declared:
            follows[name] = reads[port][0]
        writes[name] = kinds[follows[name]] if name in follows else declared
    for used in entry.uses:
        module, _, name = used.partition(".")
        extension_submodule(f"the analysis step {entry.name!r}", module, (name,))
    return PlannedStep(step.key, entry, options, reads, writes, step.write, follows)


def _check_inputs(config: AnalysisConfig) -> dict[str, str]:
    kinds = {}
    for name, spec in config.inputs.items():
        try:
            kind = get_kind(spec.kind)
        except ValueError as exc:
            raise AnalysisConfigError(f"input {name!r}: {exc}") from None
        given = {f for f in ("bvec", "tr_s") if getattr(spec, f) is not None}
        if kind.read is None:
            raise AnalysisConfigError(f"input {name!r}: {kind.name!r} is written, never read")
        if extra := sorted(given - kind.extras):
            raise AnalysisConfigError(f"input {name!r}: a {kind.name} takes no {extra}")
        if missing := sorted(kind.required - given):
            raise AnalysisConfigError(f"input {name!r}: a {kind.name} also needs {missing}")
        if spec.paths and kind.extras:
            raise AnalysisConfigError(f"input {name!r}: a {kind.name} takes one path")
        kinds[name] = kind.name
    return kinds


def plan_analysis(config: AnalysisConfig) -> Plan:
    """The steps of ``config`` with everything resolved; raises :class:`AnalysisConfigError`."""
    kinds = _check_inputs(config)
    sources = {name: name for name in kinds}
    steps: list[PlannedStep] = []
    for step in config.steps:
        try:
            planned = _plan_step(step, kinds, config)
        except (ValueError, ImportError) as exc:
            raise AnalysisConfigError(f"step {step.key!r}: {exc}") from None
        kinds |= {f"{planned.key}.{name}": kind for name, kind in planned.writes.items()}
        for name in planned.writes:
            ref = f"{planned.key}.{name}"
            sources[ref] = sources[planned.follows[name]] if name in planned.follows else ref
        steps.append(planned)
    if unread := sorted(
        set(config.inputs) - {r for s in steps for v in s.reads.values() for r in v}
    ):
        raise AnalysisConfigError(f"no step reads the inputs {unread}")
    return Plan(config, tuple(_with_frees(steps)), sources)


def _with_frees(steps: list[PlannedStep]) -> list[PlannedStep]:
    """Each value is let go after the last step that reads it, or at once when none does."""
    last: dict[str, int] = {}
    for i, step in enumerate(steps):
        last |= {f"{step.key}.{name}": i for name in step.writes}
        last |= {ref: i for refs in step.reads.values() for ref in refs}
    return [
        replace(step, frees=tuple(ref for ref, at in last.items() if at == i))
        for i, step in enumerate(steps)
    ]


def load_plan(path: str | Path) -> Plan:
    """The plan of the YAML at ``path``."""
    try:
        raw = load_yaml_strict(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise AnalysisConfigError(f"{path}: {exc}") from None
    try:
        config = AnalysisFile.model_validate(raw).analysis
    except ValidationError as exc:
        raise AnalysisConfigError(f"{path}: {_said(exc)}") from None
    return plan_analysis(config)
