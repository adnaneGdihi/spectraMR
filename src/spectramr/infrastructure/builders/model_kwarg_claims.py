"""The owners outside a constructor that take a declared ``model.model_kwargs`` key.

The judge (:func:`~spectramr.infrastructure.builders.model_kwarg_relocations.judge_model_kwargs`)
accepts a key iff the constructor's schema declares it; an owner that takes the key first
outranks the schema. :func:`settings_kwarg_claims` gathers those owners by calling the build
path's own steps (``fold_legacy_model_kwargs``, ``resolve_generator_kwargs``,
``apply_model_field_sweep``, the class's hook refusals, the builder
and the strategy), and :func:`taken_by` orders them. Nothing here reads a constructor
signature: that is :func:`spectramr.models.constructor_schema.declaration`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from spectramr.infrastructure.builders.kwarg_fate import Fate, FateKind
from spectramr.models.constructor_schema import ConstructorSchema, Declaration

__all__ = [
    "KeyClaims",
    "Taken",
    "node_kwarg_claims",
    "settings_kwarg_claims",
    "settings_states_readership",
    "states_readership",
    "taken_by",
    "undeclared_fate",
]

#: A refusing row kind -> (its fate names the owner, the class refuses it itself, undeclared).
_ROW_REFUSALS: dict[str, tuple[bool, bool, bool]] = {
    "absorbed": (True, False, False),
    "refused": (False, True, False),
    "stripped": (True, False, True),
}


@dataclass(frozen=True)
class KeyClaims:
    """What each owner outside the constructor did to one declared key; ``None`` is untouched.

    Attributes:
        refusal: The constructor's own hook message when it refuses the key.
        model_field: ``(same_value, value_repr)`` when ``apply_model_field_sweep`` replaced
            the key with ``model.<key>``.
        folded_into: The keys ``fold_legacy_model_kwargs`` replaced it with.
        ssot_owner: The block ``resolve_generator_kwargs`` reports setting it from.
        resolved: Whether the key survives ``resolve_generator_kwargs``.
        readership: The class's own ``(kind, owner)`` statement for the key.
        builder_reads: Whether ``ModelBuilder`` reads the key itself.
        strategy: The strategy class whose ``reads_model_kwargs`` names the key.
    """

    refusal: str | None = None
    model_field: tuple[bool, str] | None = None
    folded_into: str | None = None
    ssot_owner: str | None = None
    resolved: bool = True
    readership: tuple[str, str] | None = None
    builder_reads: bool = False
    strategy: str | None = None


class Taken(NamedTuple):
    """An owner's verdict on one key. ``own``: the constructor's own refusal, which the build
    raises itself. ``undeclared``: the class states it does not declare the key."""

    fate: Fate
    own: bool = False
    undeclared: bool = False


def _resolver_step(key: str, claims: KeyClaims) -> Taken | None:
    """The owner among the steps before the factory: ``model.*``, the legacy fold, an SSOT block."""
    if claims.model_field is not None:
        same, value = claims.model_field
        if same:
            return Taken(Fate(FateKind.REFUSED, f"model.{key}", "the factory passes model.*"))
        return Taken(Fate(FateKind.REFUSED, reason=f"overridden by model.{key}={value}"))
    if claims.folded_into is not None:
        return Taken(Fate(FateKind.DELIVERED, claims.folded_into, "fold_legacy_model_kwargs"))
    if claims.ssot_owner is not None:
        return Taken(Fate(FateKind.REFUSED, claims.ssot_owner, "resolve_generator_kwargs sets it"))
    if not claims.resolved:
        return Taken(Fate(FateKind.REFUSED, "resolve_generator_kwargs", "an SSOT block owns it"))
    return None


def _row_step(row: tuple[str, str], decl: Declaration) -> Taken | None:
    """The class's own statement, which decides only a key its constructor does not name."""
    kind, owner = row
    if decl not in (Declaration.READ, Declaration.SWALLOWED):
        return None
    if kind == "read":
        return Taken(Fate(FateKind.DELIVERED, owner, "read through **kwargs"))
    if kind not in _ROW_REFUSALS:
        return None
    names_owner, own, undeclared = _ROW_REFUSALS[kind]
    fate = Fate(FateKind.REFUSED, owner if names_owner else None, owner)
    return Taken(fate, own=own, undeclared=undeclared)


def taken_by(key: str, claims: KeyClaims, decl: Declaration) -> Taken | None:
    """The owner that takes ``key`` before the schema reads it, in the build path's precedence.

    ``None`` sends the key to the schema. An accepted fate (DELIVERED) is an owner
    that delivers the key; a REFUSED one names who takes it. The builder and the strategy
    take any key no owner delivers.
    """
    if claims.refusal is not None:
        return Taken(Fate(FateKind.REFUSED, reason=claims.refusal), own=True)
    row = claims.readership
    taken = _resolver_step(key, claims)
    if taken is None:
        if decl is Declaration.NAMED and not (row and row[0] in ("inert", "unread")):
            return None
        taken = _row_step(row, decl) if row is not None else None
    if taken is not None and taken.fate.kind is not FateKind.REFUSED:
        return taken
    own = row is not None and row[0] == "refused"
    if claims.builder_reads:
        return Taken(Fate(FateKind.REFUSED, "ModelBuilder", "warm start reads it"), own)
    if claims.strategy is not None:
        return Taken(Fate(FateKind.REFUSED, claims.strategy, "reads_model_kwargs"), own)
    return taken


def undeclared_fate(model_type: str, schema: ConstructorSchema, name: str | None) -> Fate:
    """The refusal of a key the constructor does not declare; ``name`` is its mapped name."""
    if name is None:
        why = f"the ParameterMapper filter list drops it for {model_type!r}"
    else:
        why = f"{model_type!r} ({schema.cls.__name__}.__init__) does not declare it"
    return Fate(FateKind.REFUSED, reason=why)


def states_readership(model_cls: type | None) -> bool:
    """Whether ``model_cls`` states its readership: it declares a closed ``kwargs_params``."""
    return getattr(model_cls, "kwargs_params", None) is not None


def settings_states_readership(settings: Any) -> bool:
    """Whether the arm's model class declares a closed ``kwargs_params``.

    False when the model type is missing or unresolvable: the registry checks own that.
    """
    model_type = getattr(getattr(settings, "model", None), "model_type", None)
    if not model_type:
        return False
    try:
        from spectramr.models.init_registry import populate_model_registry
        from spectramr.models.registry import MODEL_REGISTRY, get_model_class

        if not MODEL_REGISTRY:
            populate_model_registry()
        cls = get_model_class(str(model_type))
    except Exception:  # an unresolvable model is the registry checks' finding
        return False
    return states_readership(cls)


def node_kwarg_claims(model_type: str, model_kwargs: Mapping[str, Any]) -> dict[str, KeyClaims]:
    """Claims for a node built straight through the factory (a pipeline stage): no resolver, sweep
    or outside reader takes a key, so every key goes to the constructor schema."""
    return {key: KeyClaims() for key in model_kwargs}


def _strategy_class(settings: Any) -> type | None:
    try:
        from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

        cls = TrainingStrategyFactory().get_strategy_class(settings)
    except Exception:  # an unresolvable strategy is reported by the strategy checks
        return None
    return cls if isinstance(cls, type) else None


def settings_kwarg_claims(
    settings: Any, *, model_cls: type | None = None, strategy_cls: type | None = None
) -> dict[str, KeyClaims]:
    """``{key: KeyClaims}`` for every declared ``model_kwargs`` key along the training build path.

    Args:
        settings: A ``TrainingSettings`` (or a stand-in exposing ``model``).
        model_cls: Injected for tests; ``None`` resolves the class ``ModelBuilder`` hands the
            resolver.
        strategy_cls: Injected for tests; ``None`` resolves the arm's strategy.

    Raises:
        ValueError: When ``resolve_generator_kwargs`` refuses the config; the build raises on
            the same conflict.
    """
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
    from spectramr.infrastructure.builders.generator_kwargs_sweep import apply_model_field_sweep
    from spectramr.infrastructure.builders.kwarg_fate import _hook_refusals
    from spectramr.infrastructure.training.builders.model_builder import (
        BUILDER_READ_MODEL_KWARGS,
    )

    model_cfg = settings.model
    declared = dict(model_cfg.model_kwargs or {})
    if not declared:
        return {}
    contract_cls = model_cls
    if contract_cls is None:
        from spectramr.models.registry import get_model_class

        contract_cls = get_model_class(model_cfg.model_type)

    folded_into: dict[str, str] = {}
    fold = getattr(contract_cls, "fold_legacy_model_kwargs", None)
    if callable(fold):
        folded = fold(declared)
        added = ",".join(sorted(set(folded) - set(declared)))
        folded_into = dict.fromkeys(set(declared) - set(folded), added)

    owners: dict[str, str] = {}
    resolved = resolve_generator_kwargs(settings, model_cls=contract_cls, ssot_owners=owners)
    swept = apply_model_field_sweep(resolved, settings).declared_keys
    model_field = {
        key: (getattr(model_cfg, key, None) == declared[key], repr(getattr(model_cfg, key, None)))
        for key in declared
        if key in resolved and key not in swept
    }
    strategy = strategy_cls if strategy_cls is not None else _strategy_class(settings)
    strategy_reads = getattr(strategy, "reads_model_kwargs", None) or frozenset()
    refusals: dict[str, str] = {}
    for refusal in _hook_refusals(contract_cls, resolved, settings):
        for key in refusal.keys:
            refusals.setdefault(key, refusal.message)
    return {
        key: KeyClaims(
            refusal=refusals.get(key),
            model_field=model_field.get(key),
            folded_into=folded_into.get(key),
            ssot_owner=owners.get(key),
            resolved=key in resolved,
            builder_reads=key in BUILDER_READ_MODEL_KWARGS,
            strategy=strategy.__name__ if key in strategy_reads else None,
        )
        for key in declared
    }
