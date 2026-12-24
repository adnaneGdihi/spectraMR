"""Planted model mutations for contribute/loss_reachability: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "contribute/loss_reachability"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "fold_ignores_registration": (
        "fold_needs_registration",
        "elem(c, inl) || (folds && r)",
        "elem(c, inl) || folds",
    ),
    "inline_route_ignored": (
        "inline_route_reaches",
        "elem(c, inl) || (folds && r)",
        "folds && r",
    ),
    "fold_route_ignored": (
        "fold_route_reaches",
        "elem(c, inl) || (folds && r)",
        "elem(c, inl)",
    ),
    "undeclared_folded_at_default": (
        "undeclared_is_never_added",
        "    case Undeclared{}:\n      Refused{}",
        "    case Undeclared{}:\n      match p:\n        case Refused{}:\n          Refused{}\n"
        "        case Folds{+ts}:\n          Folds{Term{i, 1} <> ts}",
    ),
    "zero_weight_applied": (
        "zero_weight_is_skipped",
        "    case ZeroWeight{}:\n      p",
        "    case ZeroWeight{}:\n      match p:\n        case Refused{}:\n          Refused{}\n"
        "        case Folds{+ts}:\n          Folds{Term{i, 0} <> ts}",
    ),
    "declared_weight_replaced": (
        "declared_weight_is_applied",
        "Folds{Term{i, v} <> ts}",
        "Folds{Term{i, 1} <> ts}",
    ),
    "schedule_ignored": (
        "schedule_supersedes_declared",
        "add_term(i, eff(s, d, h), ",
        "add_term(i, hold(h, d), ",
    ),
    "warmup_ignored": (
        "warmup_holds_declared",
        "    case Undeclared{}:\n      hold(h, d)",
        "    case Undeclared{}:\n      d",
    ),
    "warmup_overrides_schedule": (
        "schedule_supersedes_declared",
        "    case Weight{+v}:\n      Weight{v}",
        "    case Weight{+v}:\n      hold(h, Weight{v})",
    ),
    "alias_twin_counted_twice": (
        "alias_twins_are_never_counted_twice",
        "pick(elem(c, seen), Refused{}, ",
        "pick(False{}, Refused{}, ",
    ),
    "inline_module_folded": (
        "inline_module_adds_nothing",
        "pick(elem(c, inl), fold(t, inl, seen), ",
        "pick(False{}, fold(t, inl, seen), ",
    ),
}
