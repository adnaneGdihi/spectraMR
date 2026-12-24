"""Planted model mutations for contribute/inline_weight: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "contribute/inline_weight"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "losses_wins_silently": (
        "disagreement_refuses",
        "Applies{live}, Refused{})",
        "Applies{live}, Applies{live})",
    ),
    "disagreement_falls_to_block": (
        "disagreement_refuses",
        "Applies{live}, Refused{})",
        "Applies{live}, Applies{s})",
    ),
    "agreement_applies_block": (
        "agreement_applies_live",
        "when(U32.is_eq(v, s), Applies{live}",
        "when(U32.is_eq(v, s), Applies{s}",
    ),
    "undeclared_applies_live": (
        "block_only_applies_block",
        "    case Undeclared{}:\n      Applies{s}",
        "    case Undeclared{}:\n      Applies{live}",
    ),
}
