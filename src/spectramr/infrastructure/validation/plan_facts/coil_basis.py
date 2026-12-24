"""The coil-basis fact: the declarations the load-time coil-basis refusals read, as model flags."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr.config.schemas.coil_basis_rules import (
    FLAGS,
    coil_basis_facts,
    coil_basis_refusals,
)

__all__ = ["CoilBasisFact", "coil_basis_fact"]


@dataclass(frozen=True)
class CoilBasisFact:
    """``(flag, value)`` in the model's argument order, and the routes Python refuses."""

    flags: tuple[tuple[str, bool], ...]
    refusals: tuple[str, ...]
    sources: tuple[str, ...] = (
        "coil_basis_rules.coil_basis_facts",
        "CoilBasisFacts.flags",
        "coil_basis_rules.coil_basis_refusals",
    )


def coil_basis_fact(settings: Any) -> CoilBasisFact | None:
    """The fact for a k-space cold-diffusion arm; ``None`` for any other (the intent is omitted)."""
    facts = coil_basis_facts(settings)
    flags = facts.flags()
    if not flags["kcd"]:
        return None
    return CoilBasisFact(
        flags=tuple((k, flags[k]) for k in FLAGS), refusals=coil_basis_refusals(facts)
    )
