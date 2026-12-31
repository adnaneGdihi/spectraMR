"""The model_kwargs fact: each declared key's facts for ``construct/model_kwarg_acceptance``.

Read for a k-space cold-diffusion arm from the code the judge runs: the relocation record
(``record_for``), whether an owner outside the constructor takes the key (``taken_by`` over
``settings_kwarg_claims``) or an explicit ``model.<key>`` contradicts it, and how the
constructor's schema reads the key once ``map_generator_params`` has run (``declaration``). The
proven model decides from these three; the differential test binds it to the judge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr.models.constructor_schema import Declaration

__all__ = [
    "BEND_DECL",
    "KeyFacts",
    "ModelKwargsFact",
    "key_claim",
    "model_kwargs_fact",
]

#: The model's ``Decl`` constructor for each reading of a parameter name.
BEND_DECL = {
    Declaration.NAMED: "DeclaredParam",
    Declaration.READ: "DeclaredParam",
    Declaration.SWALLOWED: "SwallowedParam",
    Declaration.UNDECLARED: "UndeclaredParam",
}
_REC = {None: "NoRecord", "ssot-copy": "SsotCopy", "moved": "MovedRec", "renamed": "RespelledRec"}
_REC |= {"child": "RespelledRec", "unbuilt": "UnbuiltRec"}


@dataclass(frozen=True)
class KeyFacts:
    """One declared key as the model's ``Rec``, ``Claim`` and ``Decl`` constructors."""

    key: str
    rec: str
    claim: str
    decl: str


@dataclass(frozen=True)
class ModelKwargsFact:
    """Every declared ``model_kwargs`` key of one arm, in sorted order."""

    keys: tuple[KeyFacts, ...] = ()
    errors: tuple[tuple[str, str], ...] = ()
    sources: tuple[str, ...] = (
        "model_kwarg_relocation_table.record_for",
        "model_kwarg_claims.settings_kwarg_claims",
        "constructor_schema.declaration",
    )


def key_claim(settings: Any, key: str, claims: Any, decl: Declaration) -> str:
    """The model's ``Claim`` of ``key``: contradicted by ``model.<key>``, taken, or neither."""
    from spectramr.infrastructure.builders.kwarg_fate import FateKind
    from spectramr.infrastructure.builders.model_field_judge import judge_model_field_contradictions
    from spectramr.infrastructure.builders.model_kwarg_claims import taken_by

    if key in judge_model_field_contradictions(settings):
        return "Contradicted"
    taken = taken_by(key, claims, decl)
    return "Claimed" if taken is not None and taken.fate.kind is FateKind.REFUSED else "Unclaimed"


def model_kwargs_fact(settings: Any) -> ModelKwargsFact | None:
    """The fact; ``None`` for an arm that builds no k-space cold-diffusion generator."""
    from spectramr.config.schemas.child_node import backbone_scope
    from spectramr.config.schemas.model import is_kspace_cold_diffusion

    model_type = getattr(getattr(settings, "model", None), "model_type", None)
    if not is_kspace_cold_diffusion(model_type):
        return None
    from spectramr.infrastructure.builders.model_kwarg_claims import settings_kwarg_claims
    from spectramr.infrastructure.builders.model_kwarg_relocation_table import record_for
    from spectramr.models.constructor_schema import (
        mapped_param_name,
        model_constructor_schema,
        read_schema,
    )

    try:
        kwargs = settings.model.model_kwargs or {}
        schema = model_constructor_schema(str(model_type))
        scope = backbone_scope(kwargs)
        keys = []
        for key, claims in sorted(settings_kwarg_claims(settings).items()):
            decl = read_schema(schema, mapped_param_name(str(model_type), key))
            rec = record_for(key, kwargs[key], schema, str(model_type), scope)
            keys.append(
                KeyFacts(
                    key,
                    _REC[None if rec is None else rec.kind],
                    key_claim(settings, key, claims, decl),
                    BEND_DECL[decl],
                )
            )
    except Exception as exc:  # recorded; the build raises it itself
        return ModelKwargsFact(errors=(("facts", f"{type(exc).__name__}: {exc}"),))
    return ModelKwargsFact(tuple(keys))
