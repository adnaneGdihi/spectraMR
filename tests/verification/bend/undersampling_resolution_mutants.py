"""Planted model mutations for construct/undersampling_resolution: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "construct/undersampling_resolution"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    # The resolver before a9c41577f3: the acceleration block silently won.
    "block_wins_disagreement": (
        "disagreeing_surfaces_refuse",
        "when(U32.is_eq(x, y), Built{x}, Refused{})",
        "Built{x}",
    ),
    "kwargs_win_disagreement": (
        "disagreeing_surfaces_refuse",
        "when(U32.is_eq(x, y), Built{x}, Refused{})",
        "Built{y}",
    ),
    "agreement_refused": (
        "agreeing_surfaces_build",
        "when(U32.is_eq(x, y), Built{x}, Refused{})",
        "when(U32.is_eq(x, y), Refused{}, Refused{})",
    ),
    "kwargs_declaration_ignored": (
        "one_surface_wins",
        "        case Some{+y}:\n          Built{y}",
        "        case Some{+y}:\n          fallback(s, l)",
    ),
    "block_declaration_falls_to_default": (
        "one_surface_wins",
        "        case None{}:\n          Built{x}",
        "        case None{}:\n          fallback(s, l)",
    ),
    "literal_skips_block_value": (
        "default_only_when_undeclared",
        "      literal(l)\n    case Some{+d}:\n      Built{d}",
        "      literal(l)\n    case Some{+d}:\n      literal(l)",
    ),
    "omitted_key_refused": (
        "default_only_when_undeclared",
        "    case None{}:\n      Omitted{}",
        "    case None{}:\n      Refused{}",
    ),
}
