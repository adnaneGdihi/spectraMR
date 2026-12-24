"""Planted model mutations for measure/metric_selection: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "measure/metric_selection"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "unknown_listed_name_skipped": (
        "unknown_listed_name_raises",
        "strict(all_reg(h <> t) && ",
        "strict(True{} && ",
    ),
    "listed_repeat_allowed": (
        "repeated_listed_metric_raises",
        "Bool.not(repeats(canons(h <> t)))",
        "True{}",
    ),
    "flag_ignores_registration": (
        "dead_flag_selects_nothing",
        "take(o && r, m, from_flags(t))",
        "take(o, m, from_flags(t))",
    ),
    "flag_ignores_switch": (
        "dead_flag_selects_nothing",
        "take(o && r, m, from_flags(t))",
        "take(r, m, from_flags(t))",
    ),
    "metric_invented": (
        "nothing_declared_measures_nothing",
        "Chosen{from_flags(fs)}",
        "Chosen{0 <> from_flags(fs)}",
    ),
    "list_overridden_by_flags": (
        "list_ignores_flags",
        "strict(all_reg(h <> t) && Bool.not(repeats(canons(h <> t))), h <> t)",
        "Chosen{from_flags(fs)}",
    ),
    "unowned_scoring_name_dropped": (
        "unowned_scoring_name_raises",
        "vstrict(all_owned(h <> t) && ",
        "vstrict(True{} && ",
    ),
    "scoring_repeat_allowed": (
        "repeated_scoring_metric_raises",
        "Bool.not(repeats(reg_canons(h <> t)))",
        "True{}",
    ),
    "empty_scoring_inherits": (
        "empty_scoring_scores_nothing",
        "        case Nil{}:\n          Chosen{[]}",
        "        case Nil{}:\n          select(ns, fs)",
    ),
    "emitted_name_scored": (
        "emitted_name_is_left_to_the_strategy",
        "    case Emitted{}:\n      rest",
        "    case Emitted{}:\n      x <> rest",
    ),
    "scoring_ignored": (
        "undeclared_scoring_inherits",
        "    case Inherit{}:\n      select(ns, fs)",
        "    case Inherit{}:\n      Chosen{[]}",
    ),
}
