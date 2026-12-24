"""Planted model mutations for contribute/loss_lists: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "contribute/loss_lists"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "undeclared_passes": (
        "undeclared_is_unverified",
        "    case Unknown{}:\n      Unverified{}",
        "    case Unknown{}:\n      Reaches{}",
    ),
    "dropped_list_folds": (
        "dropped_list_loses",
        "    case Drops{}:\n      Dropped{}",
        "    case Drops{}:\n      Reaches{}",
    ),
    "registration_ignored": (
        "folded_unbuildable_is_lost",
        "        case False{}:\n          Dropped{}",
        "        case False{}:\n          Reaches{}",
    ),
    "inline_ignored": (
        "inline_reaches",
        "when(elem(c, inl), Reaches{}, by_fold(f, r))",
        "by_fold(f, r)",
    ),
    "folded_built_lost": (
        "folded_built_reaches",
        "        case True{}:\n          Reaches{}",
        "        case True{}:\n          Dropped{}",
    ),
    "zero_weight_judged": (
        "zero_weight_is_off",
        "when(on, when(elem(c, inl), Reaches{}, by_fold(f, r)), Off{})",
        "when(elem(c, inl), Reaches{}, by_fold(f, r))",
    ),
    "unverified_passes_the_witness": (
        "unverified_is_never_a_pass",
        "    case Unverified{}:\n      unverified_on(o, legacy)",
        "    case Unverified{}:\n      o",
    ),
    "baseline_ignored_warns": (
        "unverified_off_baseline_fails",
        "    case Passes{}:\n      otherwise(legacy, Warns{}, Fails{})",
        "    case Passes{}:\n      Warns{}",
    ),
    "baseline_ignored_fails": (
        "unverified_on_baseline_warns",
        "    case Passes{}:\n      otherwise(legacy, Warns{}, Fails{})",
        "    case Passes{}:\n      Fails{}",
    ),
    "lost_term_warns": (
        "lost_term_fails",
        "    case Dropped{}:\n      Fails{}",
        "    case Dropped{}:\n      Warns{}",
    ),
    "reached_term_fails": (
        "reached_changes_nothing",
        "    case Reaches{}:\n      o",
        "    case Reaches{}:\n      Fails{}",
    ),
    "off_term_fails": (
        "off_changes_nothing",
        "    case Off{}:\n      o",
        "    case Off{}:\n      Fails{}",
    ),
}
