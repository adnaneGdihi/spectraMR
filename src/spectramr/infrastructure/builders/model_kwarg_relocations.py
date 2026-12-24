"""Article 8.3: ``model.model_kwargs`` goes to the constructor only.

:data:`MODEL_KWARG_RELOCATIONS` is the one table of the keys that left the namespace: an
SSOT copy of a block that owns the value, or a key moved to a block of its own. It feeds
the refusal message, the owner (``resolve_generator_kwargs`` pops every moved key) and
:func:`relocate_snapshot_model_kwargs`, which lifts a run snapshot written before the move.
:func:`judge_model_kwargs` is the one judge: a key is accepted iff the constructor's schema
declares it, after relocation (``constructor_schema.declaration``). A record that respells,
moves or retires the key refuses it, then an owner outside the constructor
(``model_kwarg_claims.taken_by``), and a key the schema does not declare is refused (step 2b,
reversing D10#6); a key a ``**kwargs`` constructor takes without naming it is accepted
unverified, and the build warns once on those.
:func:`misplaced_model_kwargs` is the refusals another owner, not the constructor, makes:
``ModelBuilder.build_generator`` and the audit probe raise on it; the witness reports it.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from spectramr.config.schemas.backbone_family_moves import foreign_family_knobs
from spectramr.config.schemas.child_node import DEFAULT_BACKBONE_TYPE, backbone_scope
from spectramr.infrastructure.builders.kwarg_fate import Fate, FateKind
from spectramr.infrastructure.builders.model_kwarg_child_lift import (
    scoped_message,
)
from spectramr.infrastructure.builders.model_kwarg_claims import (
    KeyClaims,
    Taken,
    taken_by,
    undeclared_fate,
)
from spectramr.infrastructure.builders.model_kwarg_relocation_table import (
    MODEL_KWARG_RELOCATIONS,
    Relocation,
    record_for,
    relocation_for,
    targets,
)
from spectramr.models.constructor_schema import (
    ConstructorSchema,
    Declaration,
    mapped_param_name,
    read_schema,
)

logger = logging.getLogger(__name__)

__all__ = [
    "MODEL_KWARG_RELOCATIONS",
    "Judgement",
    "KwargClass",
    "Relocation",
    "judge_model_kwargs",
    "misplaced_model_kwargs",
    "moved_model_kwargs",
    "refuse_misplaced_model_kwargs",
    "refuse_node_model_kwargs",
    "relocation_for",
    "warn_swallowed_model_kwargs",
]


def moved_model_kwargs(
    model_type: str | None, keys: Iterable[str], backbone: str | None = None
) -> dict[str, str]:
    """``{key: home}`` of those ``keys`` that moved for ``model_type``; ``resolve_generator_kwargs`` pops each.

    A pure table read: the scope check against the registry belongs to :func:`relocation_for`.
    """
    out: dict[str, str] = {}
    for key in keys:
        for rec in MODEL_KWARG_RELOCATIONS.get(key, ()):
            if (
                rec.kind == "moved"
                and (not rec.models or model_type in rec.models)
                and (not rec.backbones or backbone in rec.backbones)
            ):
                out[key] = str(rec.canonical)
    return out


def _message(key: str, fate: Any, rec: Relocation | None, model_type: str) -> str:
    if rec is None:
        owner = fate.target or fate.reason
        return (
            f"model.model_kwargs.{key} never reaches the {model_type!r} constructor "
            f"({owner}); remove it."
        )
    if rec.kind in ("renamed", "child"):
        return scoped_message(key, rec, model_type)
    if rec.kind == "unbuilt":
        return (
            f"model.model_kwargs.{key} is not honoured for model_type {model_type!r}: "
            f"{rec.reason}. Remove the key."
        )
    if rec.kind == "moved":
        return (
            f"model.model_kwargs.{key} moved to {rec.canonical} on {rec.since} ({rec.reason}); "
            "declare it there."
        )
    return (
        f"model.model_kwargs.{key} duplicates {rec.canonical} ({rec.reason}); remove the "
        "model_kwargs copy."
    )


class KwargClass(enum.StrEnum):
    """How the constructor's schema treats one declared ``model.model_kwargs`` key.

    STRIPPED: the constructor does not declare it, so it is refused (misplaced) rather than
    dropped unread.
    """

    REFUSED = "refused"
    DECLARED = "declared"
    STRIPPED = "stripped"
    SWALLOWED = "swallowed"


class Judgement(NamedTuple):
    """One key's class and fate; ``misplaced`` is a refusal another owner, not the constructor, makes.

    ``owner`` is the model_type whose constructor judged the key (a child's, for a nested key).
    """

    kind: KwargClass
    fate: Fate
    message: str = ""
    misplaced: bool = False
    owner: str = ""


def _classify(
    key: str,
    value: Any,
    claims: KeyClaims,
    schema: ConstructorSchema,
    model_type: str,
    backbone: str | None = None,
) -> Judgement:
    rec = record_for(key, value, schema, model_type, backbone)
    if rec is not None and rec.kind in ("renamed", "child", "unbuilt"):  # refused whatever the signature
        refused = Fate(FateKind.REFUSED, ", ".join(targets(rec)), rec.reason)
        return Judgement(KwargClass.REFUSED, refused, _message(key, refused, rec, model_type), True)
    name = mapped_param_name(model_type, key)
    decl = read_schema(schema, name)
    taken = taken_by(key, claims, decl)
    if taken is not None and taken.fate.kind is FateKind.REFUSED:
        rec = relocation_for(key, model_type, value, backbone)
        kind = KwargClass.STRIPPED if taken.undeclared else KwargClass.REFUSED
        return Judgement(kind, taken.fate, _message(key, taken.fate, rec, model_type), not taken.own)
    if taken is not None:
        return Judgement(KwargClass.DECLARED, taken.fate)
    if decl is Declaration.UNDECLARED:
        fate = undeclared_fate(model_type, schema, name)
        rec = relocation_for(key, model_type, value, backbone)
        message = _message(key, fate, rec, model_type)
        for owners, _keys in foreign_family_knobs(backbone or DEFAULT_BACKBONE_TYPE, {key: value}):
            message = (
                f"model.model_kwargs: ['{key}'] are read only by backbone_type: "
                f"{'/'.join(sorted(owners))} (got {backbone!r}). Remove them."
            )
        return Judgement(KwargClass.STRIPPED, fate, message, True)
    if decl is Declaration.SWALLOWED:
        why = f"into {schema.cls.__name__}.__init__(**kwargs)"
        return Judgement(KwargClass.SWALLOWED, Fate(FateKind.DELIVERED, name, why))
    return Judgement(KwargClass.DECLARED, Fate(FateKind.DELIVERED, name))


def judge_model_kwargs(settings: Any) -> dict[str, Judgement]:
    """``{key: Judgement}`` for every declared ``model.model_kwargs`` key; empty when none.

    The one judge: a key is accepted iff the constructor's schema declares it, after
    relocation; an owner that takes it first (``taken_by``) refuses it, and a ``**kwargs``
    swallow is accepted unverified. ``misplaced_model_kwargs`` and the census read it. A declared
    child node adds dotted keys (``kernel.params.features``) from ``judge_child_nodes``; the
    discriminator's kwargs add theirs, under ``discriminator_component.kwargs.``.
    """
    from spectramr.infrastructure.builders.discriminator_kwarg_judge import (
        judge_discriminator_kwargs,
    )

    disc = judge_discriminator_kwargs(settings)
    if not (getattr(settings.model, "model_kwargs", None) or {}):
        return disc
    from spectramr.infrastructure.builders.model_kwarg_claims import settings_kwarg_claims
    from spectramr.models.constructor_schema import model_constructor_schema

    model_type = str(settings.model.model_type)
    schema = model_constructor_schema(model_type)
    from spectramr.infrastructure.builders.child_node_judge import judge_child_nodes

    declared = settings.model.model_kwargs
    backbone = backbone_scope(declared)
    flat = {
        key: _classify(key, declared[key], claims, schema, model_type, backbone)
        for key, claims in sorted(settings_kwarg_claims(settings).items())
    }
    from spectramr.infrastructure.builders.model_field_judge import judge_model_field_contradictions

    contradicted = judge_model_field_contradictions(settings)
    return flat | contradicted | judge_child_nodes(model_type, settings.model.model_kwargs) | disc


def misplaced_model_kwargs(settings: Any) -> dict[str, str]:
    """``{key: message}`` for every declared key refused outside the constructor; empty when none.

    A resolver step or an outside reader claims the key, or the constructor does not
    declare it. The constructor's own refusal (its hook or a ``refused`` readership row)
    stays the constructor's, which raises on it itself.
    """
    return {k: j.message for k, j in judge_model_kwargs(settings).items() if j.misplaced}


def refuse_node_model_kwargs(model_type: str, model_kwargs: Mapping[str, Any], path: str) -> None:
    """Raise ``ValueError`` naming ``<path>.<key>`` for every key ``model_type`` refuses or
    does not declare, for a node built straight through the factory (a pipeline stage)."""
    if not model_kwargs:
        return
    from spectramr.infrastructure.builders.model_kwarg_claims import node_kwarg_claims
    from spectramr.models.constructor_schema import model_constructor_schema

    schema = model_constructor_schema(model_type)
    refused = []
    for key, claims in sorted(node_kwarg_claims(model_type, model_kwargs).items()):
        name = mapped_param_name(model_type, key)
        decl = read_schema(schema, name)
        taken = taken_by(key, claims, decl)
        if taken is None and decl is Declaration.UNDECLARED:
            taken = Taken(undeclared_fate(model_type, schema, name))
        if taken is not None and taken.fate.kind is FateKind.REFUSED:
            rec = relocation_for(key, model_type, model_kwargs[key])
            message = _message(key, taken.fate, rec, model_type)
            refused.append(message.replace("model.model_kwargs.", f"{path}.", 1))
    if refused:
        raise ValueError(
            "model_kwargs goes to the constructor only (Article 8.3): " + " | ".join(refused)
        )


def refuse_misplaced_model_kwargs(settings: Any) -> dict[str, Judgement]:
    """Raise ``ValueError`` naming every misplaced key and its new path; else the judgements."""
    judged = judge_model_kwargs(settings)
    misplaced = [j.message for j in judged.values() if j.misplaced]
    if misplaced:
        raise ValueError(
            "model.model_kwargs goes to the constructor only (Article 8.3): "
            + " | ".join(misplaced)
        )
    return judged


def warn_swallowed_model_kwargs(model_type: str, judged: Mapping[str, Judgement]) -> list[str]:
    """One warning naming every declared key a ``**kwargs`` constructor swallows; returns them."""
    from spectramr.models.constructor_schema import model_constructor_schema

    by_owner: dict[str, list[str]] = {}
    for key, j in sorted(judged.items()):
        if j.kind is KwargClass.SWALLOWED:
            by_owner.setdefault(j.owner or model_type, []).append(key)
    for owner, owned in by_owner.items():
        schema = model_constructor_schema(owner)
        logger.warning(
            "[model_kwargs] %s (%s) takes **kwargs and names none of %s; whether anything "
            "reads them is not checked (%s).",
            owner,
            schema.owner,
            owned,
            schema.source,
        )
    return sorted(k for keys in by_owner.values() for k in keys)
