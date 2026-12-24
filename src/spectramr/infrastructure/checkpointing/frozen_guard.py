"""Frozen-physics guard and anti-facade guard (SPEC-LIFECYCLE-001 X5, X6).

The frozen set is the physics set from ``physics_parameter_names`` (the marker predicate),
never derived from live ``requires_grad``: an unfrozen physics layer must stay in the checked
set, since that is the violation X5 catches. Checksums come from the gathered
``state["models"]`` after the FSDP gather; under rank0-only only the writer rank holds the data,
so a model whose gathered state is empty is skipped there. ``_checksum`` downcasts to float32,
so a float64 change below float32 resolution goes unseen.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn

from spectramr.core.module_utils import strip_wrapper_prefixes, unwrap_model
from spectramr.core.validation_fingerprint import input_fingerprint
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.checkpointing.manifest import Manifest
from spectramr.infrastructure.checkpointing.parents import read_parent
from spectramr.infrastructure.checkpointing.ref import CheckpointRef
from spectramr.models.physics_modules import physics_parameter_names

#: The only part a warm start loads, hence the only part whose physics a child inherits.
INHERITED_MODEL_KEY = "generator"


class FrozenLayerChangedError(RuntimeError):
    """A frozen physics parameter differs from the inherited checksum."""

    def __init__(self, name: str, before: str, after: str) -> None:
        self.name, self.before, self.after = name, before, after
        super().__init__(f"frozen parameter {name!r} changed: {before} -> {after}")


class NoOpStageError(RuntimeError):
    """A stage claims to have run but its output is its input (a facade)."""


@dataclass(frozen=True)
class StageView:
    """What the no-op rule reads of one side of a hand-off."""

    trainable: Mapping[str, str]  # "<model_key>/<param>" -> checksum of the trainable weights
    ops: Sequence[str]  # keys of the ``ops`` part
    sections: frozenset[str]  # manifest sections present outside lifecycle history


def frozen_checksums(
    state_models: Mapping[str, Mapping[str, Tensor]], names: Sequence[str]
) -> dict[str, str]:
    """Checksum of each ``"<model_key>/<param>"`` in ``names``, read from the gathered state.

    Raises ``KeyError`` for a name the state does not hold. Host-side, once per capture on the
    writer rank: one transfer per physics tensor.
    """
    out: dict[str, str] = {}
    for name in names:
        key, _, param = name.partition("/")
        out[name] = input_fingerprint(state_models[key][param])
    return out


def verify_frozen(
    inherited: Mapping[str, str], current: Mapping[str, str], *, unfreeze: Sequence[str]
) -> None:
    """Raise ``FrozenLayerChangedError`` for a changed key outside ``unfreeze`` (regex patterns).

    A pattern must match a whole inherited name (``re.fullmatch``). An inherited key absent
    from ``current`` (for instance dropped by ``policy="overlap"``) raises
    ``FrozenLayerChangedError`` with ``after="missing"``; an ``unfreeze`` pattern that is not a
    regex or matches no inherited name raises ``ConfigurationError``. Host-side, once per
    capture.
    """
    patterns = []
    for text in unfreeze:
        try:
            pattern = re.compile(text)
        except re.error as exc:
            raise ConfigurationError(f"physics unfreeze pattern {text!r} is not a regex: {exc}") from exc
        if not any(pattern.fullmatch(name) for name in inherited):
            raise ConfigurationError(
                f"physics unfreeze pattern {text!r} matches none of the {len(inherited)} inherited "
                f"physics parameters, e.g. {sorted(inherited)[:3]}"
            )
        patterns.append(pattern)
    for name in sorted(inherited):
        if any(p.fullmatch(name) for p in patterns):
            continue
        after = current.get(name, "missing")
        if after != inherited[name]:
            raise FrozenLayerChangedError(name, inherited[name], after)


def _physics_names(modules: Mapping[str, nn.Module]) -> list[str]:
    return [f"{key}/{n}" for key, m in modules.items() for n in physics_parameter_names(unwrap_model(m))]


def stamp_frozen(
    manifest: Manifest | None,
    state_models: Mapping[str, Mapping[str, Tensor]],
    modules: Mapping[str, nn.Module],
) -> Manifest | None:
    """A copy of ``manifest`` whose ``lifecycle.frozen`` is this capture's physics checksums.

    The run manifest's own ``lifecycle.frozen`` is the baseline inherited from the warm-start
    parent (see :func:`inherited_frozen`); it is verified here, then replaced. A root run has
    none and is only stamped. Collective-free: call on every rank after the state gather.
    """
    if manifest is None or "lifecycle" not in manifest:
        return manifest
    state = {k: strip_wrapper_prefixes(v) for k, v in state_models.items() if v}
    names = [n for n in _physics_names(modules) if n.partition("/")[0] in state]
    current = frozen_checksums(state, names)
    lifecycle = manifest["lifecycle"]
    inherited = lifecycle.get("frozen")
    stamped: dict[str, Any] = {"frozen": current}
    if inherited is not None:
        # "unfreeze" in the baseline is the run's explicit override declaration (inherit_frozen).
        declared = "unfreeze" in lifecycle
        changed = sorted(n for n in inherited if declared and current.get(n, inherited[n]) != inherited[n])
        verify_frozen(inherited, current, unfreeze=[re.escape(n) for n in changed])
        if declared:
            stamped["unfreeze"] = changed
    return {**manifest, "lifecycle": {**lifecycle, **stamped}}  # type: ignore[typeddict-item]


def inherited_frozen(parent: CheckpointRef) -> dict[str, str] | None:
    """The physics checksums the warm-start parent stamped for its generator, or ``None``.

    ``None`` for a parent written before the stamp (legacy or unstamped): nothing to compare
    against. Host-side, once per run (reads the parent file).
    """
    manifest = read_parent(parent)[1]
    frozen: Any = None if "legacy" in manifest else manifest.get("lifecycle", {}).get("frozen")
    if frozen is None:
        return None
    return {k: v for k, v in frozen.items() if k.startswith(f"{INHERITED_MODEL_KEY}/")}


def inherit_frozen(
    manifest: Manifest | None, parent: CheckpointRef | None, *, allow_override: bool = False
) -> Manifest | None:
    """``manifest`` carrying the parent's physics checksums as the baseline its captures verify.

    A run with no parent, or a parent that stamped none, is returned unchanged.
    ``allow_override`` (``model.allow_frozen_physics_override``) declares this run's own
    deliberate change of that physics: ``stamp_frozen`` then records the changed names under
    ``lifecycle.unfreeze``. Never carried by a parent's file into its child.
    """
    frozen = None if manifest is None or not parent else inherited_frozen(parent)
    if frozen is None or manifest is None:
        return manifest
    lifecycle = {**manifest["lifecycle"], "frozen": frozen}
    if allow_override:
        lifecycle["unfreeze"] = []
    return {**manifest, "lifecycle": lifecycle}  # type: ignore[typeddict-item]


def refuse_noop_stage(parent: StageView, child: StageView, *, trains_nothing: bool) -> None:
    """Raise ``NoOpStageError`` when ``child`` is a facade of ``parent``.

    A training child (``trains_nothing=False``) whose trainable checksums equal the parent's
    raises. An operation (``trains_nothing=True``) raises when its output matches its input,
    adds no ``ops`` key and no manifest section. Host-side, once per hand-off (prototype, not measured).
    """
    changed = parent.trainable != child.trainable
    if not trains_nothing:
        if not changed:
            raise NoOpStageError("training child's trainable weights equal its parent's: nothing trained")
        return
    recorded = set(child.ops) - set(parent.ops) or child.sections - parent.sections
    if not changed and not recorded:
        raise NoOpStageError("operation output equals its input and records no ops key or section")


__all__ = [
    "FrozenLayerChangedError",
    "NoOpStageError",
    "StageView",
    "frozen_checksums",
    "inherit_frozen",
    "inherited_frozen",
    "refuse_noop_stage",
    "stamp_frozen",
    "verify_frozen",
]
