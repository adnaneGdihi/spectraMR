"""The flat ``model_kwargs`` keys each migrated backbone family moved into its ``backbone`` node.

``FAMILY_MOVES`` is frozen data: one row per family, naming each flat key and where it went.
:func:`family_entries` turns it into records scoped to ``kspace_cold_diffusion`` and the
family's ``backbone_type`` values, so a backbone accepts exactly one spelling: the flat key is
refused for a migrated backbone, and a snapshot is lifted into the node. The table
(``model_kwarg_relocation_table``) merges these in.
"""

from __future__ import annotations

from spectramr.config.schemas.backbone_family_moves import DEAD_PREFIX, FAMILY_MOVES
from spectramr.infrastructure.builders.model_kwarg_relocation_record import Relocation

__all__ = ["FAMILY_MOVES", "family_entries"]

_MODEL = ("kspace_cold_diffusion",)

def family_entries() -> dict[str, tuple[Relocation, ...]]:
    """``{flat key: scoped records}`` for every migrated family."""
    out: dict[str, list[Relocation]] = {}
    for backbones, moves in FAMILY_MOVES.items():
        for key, path in moves.items():
            node = path.startswith("backbone.")
            dead = path.startswith(DEAD_PREFIX)
            out.setdefault(key, []).append(
                Relocation(
                    "" if dead else (path,) if node else path,
                    "unbuilt" if dead else "child" if node else "moved",
                    "2026-11-24",
                    path.removeprefix(DEAD_PREFIX)
                    if dead
                    else "the backbone is a child node, {type, params}"
                    if node
                    else "the backbone takes it from the acquisition, which owns it",
                    _MODEL,
                    "",
                    backbones,
                )
            )
    return {key: tuple(recs) for key, recs in out.items()}
