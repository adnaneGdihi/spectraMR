"""Planted model mutations for contribute/loss_weight_table: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "contribute/loss_weight_table"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "conflict_picks_the_first": (
        "disagreement_refuses",
        "pick(agrees(v, t), pick(flag_off,",
        "pick(True{}, pick(flag_off,",
    ),
    "disabled_entry_keeps_its_weight": (
        "disabled_entry_is_inert",
        "    case False{}:\n      Entry{0, False{}, False{}}",
        "    case False{}:\n      Entry{v, False{}, Bool.not(U32.is_eq(v, 0))}",
    ),
    "disable_flag_ignored": (
        "disabled_flag_is_inert",
        "pick(flag_off, Entry{0, False{}, False{}}, enabled_entry(",
        "pick(False{}, Entry{0, False{}, False{}}, enabled_entry(",
    ),
    "absent_warmup_holds_nothing": (
        "default_warmup_iff_absent",
        "    case Default{}:\n      elem(n, dflt)",
        "    case Default{}:\n      False{}",
    ),
    # The old shape: an empty written list read as absent, so the default set leaked in.
    "written_warmup_keeps_the_default": (
        "written_warmup_replaces_default",
        "    case Given{+l}:\n      elem(n, l)",
        "    case Given{+l}:\n      Bool.or(elem(n, l), elem(n, dflt))",
    ),
    "null_band_scores_kept_bins": (
        "pre_dc_disjoint",
        "Bool.and(Bool.not(m), a)",
        "a",
    ),
    # The old shape: with no declared plane, a full rung fell back to the uniform L1 even
    # with the rung term on, so both terms scored the same bins.
    "fallback_ignores_the_rung_term": (
        "pre_dc_disjoint",
        "Bool.and(Bool.not(rung_on), a)",
        "a",
    ),
    # The old shape: the rung weight was the mask, never clipped to the acquired plane.
    "rung_weight_unclipped": (
        "pre_dc_within_acquired",
        "Bool.and(known, Bool.and(m, a))",
        "Bool.and(known, m)",
    ),
    # The old shape: an unknown mask fell back to the uniform L1 over the whole plane.
    "unknown_mask_scores_the_plane": (
        "pre_dc_within_acquired",
        "        case False{}:\n          a\n",
        "        case False{}:\n          True{}\n",
    ),
    "off_null_band_still_weighs": (
        "pre_dc_off_weighs_nothing",
        "    case False{}:\n      False{}\n    case True{}:\n      match known:",
        "    case False{}:\n      a\n    case True{}:\n      match known:",
    ),
    "t0_rung_loses_its_gradient": (
        "pre_dc_t0_keeps_the_support",
        "            case True{}:\n              Bool.and(Bool.not(rung_on), a)",
        "            case True{}:\n              False{}",
    ),
}
