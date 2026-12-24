"""Planted model mutations for declare/config_renames: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "declare/config_renames"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route.
MODEL: dict[str, tuple[str, str, str]] = {
    "fold_overwrites_a_differing_canonical": (
        "differing_canonical_refuses",
        "    case CDiffer{}:\n      Refused{KDisagree{}}",
        "    case CDiffer{}:\n      Folded{neg}",
    ),
    "fold_drops_the_legacy_on_disagreement": (
        "differing_canonical_refuses",
        "    case CDiffer{}:\n      Refused{KDisagree{}}",
        "    case CDiffer{}:\n      Dropped{}",
    ),
    "equal_canonical_folds_again": (
        "equal_canonical_drops_the_legacy_key",
        "    case CEqual{}:\n      Dropped{}",
        "    case CEqual{}:\n      Folded{neg}",
    ),
    "non_block_on_the_path_is_overwritten": (
        "non_block_on_the_path_refuses",
        "    case CNotBlock{}:\n      Refused{KNotBlock{}}",
        "    case CNotBlock{}:\n      Folded{neg}",
    ),
    "raise_record_passes_through": (
        "retired_key_always_refuses",
        "    case Retired{}:\n      Refused{KRetired{}}\n    case Staged{}:\n      admit(",
        "    case Retired{}:\n      Untouched{}\n    case Staged{}:\n      admit(",
    ),
    "unrecorded_key_is_refused": (
        "unrecorded_key_is_untouched",
        "    case NoRec{}:\n      Untouched{}\n    case Retired{}:\n      Refused{KRetired{}}\n    case Staged{}:\n      admit(",
        "    case NoRec{}:\n      Refused{KRetired{}}\n    case Retired{}:\n      Refused{KRetired{}}\n    case Staged{}:\n      admit(",
    ),
    "drained_record_still_folds": (
        "drained_record_refuses",
        "        case Staged{}:\n          Retired{}",
        "        case Staged{}:\n          Staged{}",
    ),
    "negation_dropped": (
        "fold_changes_the_value_only_by_its_declared_negation",
        "    case True{}:\n      match isbool:\n        case True{}:\n          walk(True{}, k)",
        "    case True{}:\n      match isbool:\n        case True{}:\n          walk(False{}, k)",
    ),
    "negation_applied_to_a_plain_rename": (
        "fold_changes_the_value_only_by_its_declared_negation",
        "    case False{}:\n      walk(False{}, k)",
        "    case False{}:\n      walk(True{}, k)",
    ),
    "negation_accepts_a_non_bool": (
        "negation_needs_a_bool",
        "        case False{}:\n          Refused{KNotBool{}}",
        "        case False{}:\n          walk(True{}, k)",
    ),
    "plain_rename_inspects_the_value_type": (
        "plain_rename_ignores_the_value_type",
        "    case False{}:\n      walk(False{}, k)",
        "    case False{}:\n      match isbool:\n        case True{}:\n          walk(False{}, k)\n        case False{}:\n          Refused{KNotBool{}}",
    ),
    "absent_canonical_loses_the_value": (
        "absent_canonical_receives_the_value",
        "    case CAbsent{}:\n      Folded{neg}",
        "    case CAbsent{}:\n      Dropped{}",
    ),
    "absent_key_is_decided": (
        "absent_key_is_untouched",
        "  match present:\n    case False{}:\n      Untouched{}",
        "  match present:\n    case False{}:\n      by_class(effective(drained, c), neg, isbool, k)",
    ),
    "fold_leaves_the_legacy_key": (
        "folding_is_idempotent",
        "    case Folded{+n}:\n      False{}",
        "    case Folded{+n}:\n      True{}",
    ),
}
