"""Planted model mutations for construct/calibration_region: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "construct/calibration_region"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "fit_check_dropped": (
        "box_outside_the_core_refused",
        "when(too_wide(acs, h, w, side), Refused{}, Admitted{})",
        "Admitted{}",
    ),
    "fitting_box_refused": (
        "laddered_arm_reads_only_core",
        "when(too_wide(acs, h, w, side), Refused{}, Admitted{})",
        "Refused{}",
    ),
    # The comparison one step off: a box exactly the core's side is refused.
    "box_equal_to_core_refused": (
        "laddered_arm_reads_only_core",
        "U32.is_gt(U32.min(acs, h), side)",
        "U32.is_ge(U32.min(acs, h), side)",
    ),
    "width_axis_ignored": (
        "box_outside_the_core_refused",
        "Bool.or(U32.is_gt(U32.min(acs, h), side), U32.is_gt(U32.min(acs, w), side))",
        "U32.is_gt(U32.min(acs, h), side)",
    ),
    "coreless_family_admitted": (
        "core_not_kept_at_every_rung_refused",
        "    case NoCore{}:\n      Refused{}",
        "    case NoCore{}:\n      Admitted{}",
    ),
    "unkept_core_admitted": (
        "core_not_kept_at_every_rung_refused",
        "    case NoAxis{}:\n      Refused{}",
        "    case NoAxis{}:\n      Admitted{}",
    ),
    # Cannot verify read as a pass (constitution Article 5).
    "unbuildable_ladder_unchecked": (
        "core_not_kept_at_every_rung_refused",
        "    case Unbuildable{}:\n      Refused{}",
        "    case Unbuildable{}:\n      NotChecked{}",
    ),
    "no_ladder_admitted": (
        "unchecked_core_never_admitted",
        "    case NoLadder{}:\n      NotChecked{}",
        "    case NoLadder{}:\n      Admitted{}",
    ),
    "boxless_estimator_admitted": (
        "unchecked_core_never_admitted",
        "      read_core(acs, l)\n    case False{}:\n      NotChecked{}",
        "      read_core(acs, l)\n    case False{}:\n      Admitted{}",
    ),
    "full_input_checked_as_core": (
        "historical_arm_never_refused",
        "        case FullInput{}:\n          NotChecked{}",
        "        case FullInput{}:\n          core_region(box, acs, l)",
    ),
    "undeclared_defaults_to_core": (
        "historical_arm_never_refused",
        "        case Undeclared{}:\n          NotChecked{}",
        "        case Undeclared{}:\n          core_region(box, acs, l)",
    ),
    "unknown_region_falls_to_default": (
        "unknown_region_refused",
        "        case OtherRegion{}:\n          Refused{}",
        "        case OtherRegion{}:\n          NotChecked{}",
    ),
    "maps_ignored": (
        "model_without_maps_untouched",
        "  match maps:\n    case False{}:\n      NotChecked{}",
        "  match maps:\n    case False{}:\n      Refused{}",
    ),
    # The cohort narrowing (owner decision 2026-11-22): one plant per cohort route.
    "cohort_full_input_admitted": (
        "cohort_validation_maps_read_rung_measurable_bins",
        "        case FullInput{}:\n          True{}",
        "        case FullInput{}:\n          False{}",
    ),
    # Falls through to the default (Article 6): an undeclared region read as the core.
    "cohort_undeclared_read_as_core": (
        "cohort_validation_maps_read_rung_measurable_bins",
        "        case Undeclared{}:\n          True{}",
        "        case Undeclared{}:\n          False{}",
    ),
    "cohort_refuses_core": (
        "cohort_admits_guaranteed_core",
        "        case GuaranteedCore{}:\n          False{}",
        "        case GuaranteedCore{}:\n          True{}",
    ),
    # The narrowing applied to every arm: a non-cohort arm on full_input_acs is refused.
    "cohort_flag_ignored": (
        "historical_arm_keeps_its_admission",
        "when(cohort_refuses(cohort, r),",
        "when(cohort_refuses(True{}, r),",
    ),
    "cohort_witness_dropped": (
        "cohort_validation_maps_read_rung_measurable_bins",
        "when(cohort_refuses(cohort, r), Refused{}, admission(maps, r, box, acs, l))",
        "admission(maps, r, box, acs, l)",
    ),
}
