"""Planted model mutations for measure/selection_admissibility: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "measure/selection_admissibility"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    # max(0.0, nan) read an unmeasurable guard as a perfect pass.
    "nan_guard_passes": (
        "guard_term_lattice",
        "    case NonFinite{}:\n      Unmeasurable{}",
        "    case NonFinite{}:\n      Clean{}",
    ),
    "over_limit_passes": (
        "guard_term_lattice",
        "    case Over{}:\n      Exceeds{}",
        "    case Over{}:\n      Clean{}",
    ),
    # The pre-#4080 loop: `continue` when the SNR or the ratio was not stamped.
    "missing_snr_skipped": (
        "missing_ring_input_raises",
        "        case SnrMissing{}:\n          Raised{}",
        "        case SnrMissing{}:\n          Clean{}",
    ),
    "missing_ratio_skipped": (
        "missing_ring_input_raises",
        "    case Missing{}:\n      Raised{}\n    case NonFinite{}:\n      e",
        "    case Missing{}:\n      Clean{}\n    case NonFinite{}:\n      e",
    ),
    # The pre-#4080 `snr >= SNR_GUARD_MIN` is False for a NaN SNR, so the ring went unguarded.
    "nonfinite_snr_unguarded": (
        "nonfinite_snr_fails_the_guard",
        "present(r, Unmeasurable{})",
        "present(r, Clean{})",
    ),
    # The pre-#4080 `continue` on a non-finite power ratio (V3).
    "nan_ratio_continue": (
        "nonfinite_ratio_fails_the_guard",
        "        case Guarded{}:\n          excess(r)",
        "        case Guarded{}:\n          match r:\n            case NonFinite{}:\n"
        "              Clean{}\n            case Missing{}:\n              Raised{}\n"
        "            case Within{}:\n              Clean{}\n            case Over{}:\n"
        "              Exceeds{}",
    ),
    "guarded_ring_unguarded": (
        "guarded_ring_is_the_hinge",
        "        case Guarded{}:\n          excess(r)",
        "        case Guarded{}:\n          present(r, Clean{})",
    ),
    "low_snr_guarded": (
        "snr_below_threshold_is_unguarded",
        "present(r, Clean{})",
        "excess(r)",
    ),
    "high_ring_dropped": (
        "rung_reads_every_guard",
        "add(ring_excess(b), ring_excess(c))",
        "ring_excess(b)",
    ),
    "first_rung_only": (
        "excess_reads_every_rung",
        "add(rung_excess(h), total(t))",
        "rung_excess(h)",
    ),
    # 0 * inf is NaN: a zero penalty let a failed guard through as a finite composite.
    "failed_guard_finite": (
        "failed_guard_is_unselectable",
        "    case Unmeasurable{}:\n      Stamped{Infinite{}, True{}}",
        "    case Unmeasurable{}:\n      Stamped{Finite{}, True{}}",
    ),
    # The pre-#4080 composite averaged whichever ring survived (V2).
    "single_ring_average": (
        "ring_composite_needs_every_ring",
        "keep_if(m2, composite(e))",
        "composite(e)",
    ),
    "no_ring_composite": (
        "absent_error_column_refused",
        "    case False{}:\n      Refused{}\n\ndef ring_rule",
        "    case False{}:\n      composite(e)\n\ndef ring_rule",
    ),
    "absent_hfen_composed": (
        "absent_error_column_refused",
        "  match p:\n    case False{}:\n      Refused{}",
        "  match p:\n    case False{}:\n      composite(e)",
    ),
    "guard_off_ladder_admitted": (
        "guard_rungs_within_the_ladder",
        "verdict(Bool.and(subset(rungs, ladder), declared))",
        "verdict(declared)",
    ),
    "undeclared_metrics_admitted": (
        "guard_rungs_within_the_ladder",
        "verdict(Bool.and(subset(rungs, ladder), declared))",
        "verdict(subset(rungs, ladder))",
    ),
    "unread_rungs_admitted": (
        "unread_guard_rungs_refused",
        "verdict(Bool.not(Bool.or(authored, Bool.not(is_default(rungs)))))",
        "Clear{}",
    ),
    "zf_mean_over_present_rungs": (
        "zf_mean_needs_every_rung",
        "stamp(any(ps), Bool.and(complete, all(ps)))",
        "stamp(any(ps), complete)",
    ),
    # The pre-fix _stamp_accel_mean: `_mean` over whichever rungs carried the metric.
    "accel_mean_over_present_rungs": (
        "accel_mean_needs_every_rung",
        "stamp(any(ps), Bool.and(all(ps), complete))",
        "stamp(any(ps), complete)",
    ),
    "partial_cascade_stamps_mean": (
        "accel_mean_needs_every_rung",
        "stamp(any(ps), Bool.and(all(ps), complete))",
        "stamp(any(ps), all(ps))",
    ),
}
