"""Planted model mutations for measure/metric_transform: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "measure/metric_transform"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    # C7: resolve_metric_transform.
    # The pre-ruling validation path: the scoring key won a disagreement.
    "scoring_wins_disagreement": (
        "disagreeing_declarations_refuse",
        "        case Some{+y}:\n          U32.is_eq(x, y)",
        "        case Some{+y}:\n          True{}",
    ),
    "agreement_refused": (
        "agreeing_declarations_apply",
        "        case Some{+y}:\n          U32.is_eq(x, y)",
        "        case Some{+y}:\n          False{}",
    ),
    # The pre-ruling training path: a lone metrics.transform ran there alone.
    "lone_training_declaration_admitted": (
        "lone_training_declaration_must_name_the_default",
        "        case None{}:\n          U32.is_eq(x, d)",
        "        case None{}:\n          True{}",
    ),
    "restated_default_refused": (
        "default_only_when_undeclared",
        "        case None{}:\n          U32.is_eq(x, d)",
        "        case None{}:\n          False{}",
    ),
    # A refusal read as "no transform": the arm scores raw tensors in silence.
    "disagreement_runs_nothing": (
        "disagreeing_declarations_refuse",
        "settled(sup, c, s, d, k), Disagreed{})",
        "settled(sup, c, s, d, k), Suppressed{})",
    ),
    "declared_falls_to_default": (
        "scoring_declaration_is_applied",
        "      checked(y, k, Declared{y})",
        "      checked(d, k, Default{d})",
    ),
    "default_hard_coded": (
        "default_only_when_undeclared",
        "      checked(d, k, Default{d})",
        "      checked(0, k, Default{0})",
    ),
    "unknown_name_runs": (
        "unknown_transform_refused",
        "  when(U32.is_le(n, k), o, Unknown{})",
        "  o",
    ),
    "last_registered_name_refused": (
        "scoring_declaration_is_applied",
        "U32.is_le(n, k)",
        "U32.is_lt(n, k)",
    ),
    "suppression_ignored": (
        "suppression_runs_no_transform",
        "    case True{}:\n      Suppressed{}",
        "    case True{}:\n      scored(s, d, k)",
    ),
    "caller_name_ignored": (
        "caller_name_is_applied",
        "        case Some{+n}:\n          checked(n, k, ByCaller{n})",
        "        case Some{+n}:\n          scored(s, d, k)",
    ),
}
