"""Planted model mutations for wire/param_groups: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "wire/param_groups"

_NORM = "Bool.or(Bool.or(isn, Bool.and(nd1, Bool.not(bfit))), is_cat(d, Norm{}))"
_TWO = "[Group{keys, Kept{}, Con{h2, t2}}, Group{keys, Zeroed{}, Con{h, t}}]"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "token_prefix_matches": (
        "position_fit_is_an_exact_token",
        "        case Con{+h2, +t2}:\n          False{}\n    case Con{+h, +t}:",
        "        case Con{+h2, +t2}:\n          True{}\n    case Con{+h, +t}:",
    ),
    "mask_token_ignored": (
        "position_fit_is_an_exact_token",
        "str_eq(leaf, word_mask_token())",
        "False{}",
    ),
    "bias_matches_a_prefix": (
        "bias_fit_is_an_exact_token",
        "  [98, 105, 97, 115]",
        "  [98, 105, 97]",
    ),
    "position_matches_substring": (
        "lookalike_names_fit_nothing",
        "  [112, 111, 115, 105, 116, 105, 111, 110]",
        "  [112, 111, 115, 105, 116, 105, 111, 110, 97, 108]",
    ),
    "bias_before_position": (
        "relative_position_bias_table_is_position",
        "Bool.and(cp, Bool.or(pfit, is_cat(d, Position{})))",
        "Bool.and(Bool.and(cp, Bool.not(bfit)), Bool.or(pfit, is_cat(d, Position{})))",
    ),
    "bias_name_makes_norm": (
        "a_name_never_makes_norm",
        _NORM,
        "Bool.or(" + _NORM + ", bfit)",
    ),
    "class_category_ignored": (
        "model_is_spec",
        "        case Gamma{} Gamma{}:\n          True{}",
        "        case Gamma{} Gamma{}:\n          False{}",
    ),
    "undeclared_norm_assigned": (
        "undeclared_category_never_assigned",
        "Bool.and(cn, " + _NORM + ")",
        "Bool.and(True{}, " + _NORM + ")",
    ),
    "fitting_bias_dropped": (
        "a_fitting_declared_category_is_assigned",
        "LBias{}, Bool.pick(",
        "Unclassified{}, Bool.pick(",
    ),
    "gamma_yields_to_position": (
        "gamma_comes_first",
        "Bool.and(cg, Bool.or(gfit",
        "Bool.and(Bool.and(cg, Bool.not(cp)), Bool.or(gfit",
    ),
    "position_yields_to_norm": (
        "position_comes_before_bias_and_norm",
        "Bool.and(cp, Bool.or(pfit",
        "Bool.and(Bool.and(cp, Bool.not(cn)), Bool.or(pfit",
    ),
    "bias_yields_to_norm": (
        "bias_comes_before_norm",
        "Bool.and(cb, Bool.or(bfit",
        "Bool.and(Bool.and(cb, Bool.not(cn)), Bool.or(bfit",
    ),
    "norm_labels_swapped": (
        "norm_is_reported_by_module_type",
        "Bool.pick(Label, isn, LNormLayer{}, LOneDim{})",
        "Bool.pick(Label, isn, LOneDim{}, LNormLayer{})",
    ),
    "class_norm_unclaimed": (
        "declared_class_category_claims",
        "        case Norm{} Norm{}:\n          True{}",
        "        case Norm{} Norm{}:\n          False{}",
    ),
    "invalid_category_ignored": (
        "invalid_class_category_refused",
        "Bool.pick(Label, invalid(d), Refused{}",
        "Bool.pick(Label, False{}, Refused{}",
    ),
    "frozen_parameter_classified": (
        "frozen_parameter_unclassified",
        "Bool.pick(Label, req, decide(",
        "Bool.pick(Label, True{}, decide(",
    ),
    "shared_parameter_relabelled": (
        "first_classifying_visit_wins",
        "Bool.not(mem(p, found))",
        "True{}",
    ),
    "unclassified_visit_claims": (
        "first_classifying_visit_wins",
        "Bool.and(classifies(l), ",
        "Bool.and(True{}, ",
    ),
    "refusal_swallowed": (
        "refused_visit_raises",
        "stop(refuses(l), ",
        "stop(False{}, ",
    ),
    "nothing_matched_applied": (
        "nothing_matched_is_rejected",
        "        case Nil{}:\n          Rejected{}",
        "        case Nil{}:\n          Applied{}",
    ),
    "zero_decay_group_split": (
        "zero_decay_group_left_whole",
        "    case True{}:\n      [Group{keys, Kept{}, every}]",
        "    case True{}:\n      [Group{keys, Zeroed{}, every}]",
    ),
    "excluded_also_decayed": (
        "split_partitions_the_group",
        "pick(Bool.not(e), i, decayed(t))",
        "Con{i, decayed(t)}",
    ),
    "empty_decayed_group_kept": (
        "split_partitions_the_group",
        "            case Nil{}:\n              [Group{keys, Zeroed{}, Con{h, t}}]",
        "            case Nil{}:\n              [Group{keys, Kept{}, []}, Group{keys, Zeroed{}, Con{h, t}}]",
    ),
    "sibling_keeps_decay": (
        "split_partitions_the_group",
        _TWO,
        "[Group{keys, Kept{}, Con{h2, t2}}, Group{keys, Kept{}, Con{h, t}}]",
    ),
    "sibling_drops_group_keys": (
        "split_partitions_the_group",
        _TWO,
        "[Group{keys, Kept{}, Con{h2, t2}}, Group{[], Zeroed{}, Con{h, t}}]",
    ),
    "unexcluded_group_split": (
        "split_partitions_the_group",
        "        case Nil{}:\n          [Group{keys, Kept{}, every}]",
        "        case Nil{}:\n          [Group{keys, Kept{}, every}, Group{keys, Zeroed{}, []}]",
    ),
}
