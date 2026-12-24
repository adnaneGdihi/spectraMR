"""Planted Python mutants for test_bend_sampler_sweep_admission: (old, new) source edits.

GRID edits apply once to config/schemas/sampler_sweep.py (the grid-rule owner), DECISION
and ADAPTER edits to infrastructure/training/sampler_sweep_admission.py; one per row of the
decision table, and one per fact the adapter reads.
"""

from __future__ import annotations

_PAIRS = "if any(b <= a for a, b in pairwise(values)):"
_DUP = "if len(set(values)) != len(values):"

GRID: dict[str, tuple[str, str]] = {
    "unknown_axis_admitted": ("if axis not in SWEEP_AXES:", "if False:"),
    "empty_grid_admitted": ("if not values:", "if False:"),
    "non_finite_skipped": ("if not all(math.isfinite(v) for v in values):", "if False:"),
    "below_one_skipped": ("if any(v < 1 for v in values):", "if False:"),
    "duplicate_skipped": (_DUP, "if False:"),
    "not_increasing_skipped": (_PAIRS, "if False:"),
    "not_increasing_before_duplicate": (
        _DUP + '\n        return "duplicate"\n    ' + _PAIRS + '\n        return "not_increasing"',
        _PAIRS + '\n        return "not_increasing"\n    ' + _DUP + '\n        return "duplicate"',
    ),
    "nfe_integer_skipped": (
        'if axis == "nfe" and any(float(v) != int(v) for v in values):',
        "if False:",
    ),
}

DECISION: dict[str, tuple[str, str]] = {
    "no_test_set_ignored": ('("no_test_set", not test_set_declared),', ""),
    "calibration_ignored": ('("calibration_owns_test", calibration_owns_test),', ""),
    "calibration_before_test_set": (
        '("no_test_set", not test_set_declared),\n        ("calibration_owns_test", calibration_owns_test),',
        '("calibration_owns_test", calibration_owns_test),\n        ("no_test_set", not test_set_declared),',
    ),
    "cfg_field_guidance_ignored": ("if not field_guided:", "if False:"),
    "cfg_null_path_ignored": ("if not guidance_trained:", "if False:"),
    "cfg_reads_steps": ("if not field_guided:", "if not field_guided or step_consumer is None:"),
    "nfe_step_consumer_ignored": ("if step_consumer is None:", "if False:"),
    "nfe_reads_guidance": (
        "if step_consumer is None:",
        "if step_consumer is None or not field_guided:",
    ),
    "nfe_horizon_ignored": ("max(values) > max_nfe", "False"),
    "nfe_horizon_off_by_one": ("max(values) > max_nfe", "max(values) >= max_nfe"),
    "nfe_horizon_on_the_smallest": ("max(values) > max_nfe", "min(values) > max_nfe"),
    "nondeterministic_admitted": ("if not deterministic:", "if False:"),
    "cfg_nondeterministic_admitted": (
        'return _refuse("cfg_null_path_untrained")\n    else:',
        'return _refuse("cfg_null_path_untrained")\n        deterministic = True\n    else:',
    ),
    "admitted_with_a_reason": (
        "_ADMIT = Admission(admitted=True, reason=None)",
        '_ADMIT = Admission(admitted=True, reason="admitted")',
    ),
}

ADAPTER: dict[str, tuple[str, str]] = {
    "test_set_unread": ("test_set_declared=declares_test_set(config)", "test_set_declared=True"),
    "calibration_unread": (
        'calibration_owns_test=getattr(strategy, "calibration_needs_test_loader", False) is True',
        "calibration_owns_test=False",
    ),
    "field_guided_misread": (
        "field_guided=facts.field_guided",
        "field_guided=facts.guidance_trained",
    ),
    "guidance_trained_unread": ("guidance_trained=facts.guidance_trained", "guidance_trained=True"),
    "step_consumer_unread": ("step_consumer=facts.step_consumer", 'step_consumer="ddim"'),
    "max_nfe_unread": ("max_nfe=facts.max_nfe", "max_nfe=None"),
    "deterministic_unread": ("deterministic=facts.deterministic", "deterministic=True"),
}

LAW_SET = "wire/sampler_sweep_admission"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "unknown_axis_checked_as_cfg": (
        "reason_is_first_match",
        "    case AxOther{}:\n      UnknownAxis{}",
        "    case AxOther{}:\n      grid_rows(g, False{})",
    ),
    "empty_grid_admitted": (
        "admitted_grid_is_valid",
        "    case G0{}:\n      EmptyGrid{}",
        "    case G0{}:\n      Clear{}",
    ),
    "non_finite_skipped": (
        "admitted_grid_is_valid",
        "pick(nf, NonFinite{}, ",
        "pick(False{}, NonFinite{}, ",
    ),
    "below_one_skipped": (
        "admitted_grid_is_valid",
        "pick(lo, BelowOne{}, ",
        "pick(False{}, BelowOne{}, ",
    ),
    "duplicate_skipped": (
        "reason_is_first_match",
        "pick(dup, Duplicate{}, ",
        "pick(False{}, Duplicate{}, ",
    ),
    "not_increasing_skipped": (
        "admitted_grid_is_valid",
        "pick(dec, NotIncreasing{}, ",
        "pick(False{}, NotIncreasing{}, ",
    ),
    "nfe_integer_skipped": (
        "nfe_values_integral",
        "pick(nonint, NfeNotInteger{}, ",
        "pick(False{}, NfeNotInteger{}, ",
    ),
    "duplicate_after_not_increasing": (
        "reason_is_first_match",
        "pick(dup, Duplicate{}, pick(dec, NotIncreasing{}, ",
        "pick(dec, NotIncreasing{}, pick(dup, Duplicate{}, ",
    ),
    "no_test_set_ignored": (
        "no_test_set_refuses",
        "when(test, when(cal, refuse(CalibrationOwnsTest{}), by_axis(ax, g, fg, gt, sc, h, det)), refuse(NoTestSet{}))",
        "when(cal, refuse(CalibrationOwnsTest{}), by_axis(ax, g, fg, gt, sc, h, det))",
    ),
    "calibration_ignored": (
        "calibration_owns_test_refuses",
        "when(cal, refuse(CalibrationOwnsTest{}), by_axis(",
        "when(False{}, refuse(CalibrationOwnsTest{}), by_axis(",
    ),
    "calibration_before_test_set": (
        "reason_is_first_match",
        "when(test, when(cal, refuse(CalibrationOwnsTest{}), by_axis(ax, g, fg, gt, sc, h, det)), refuse(NoTestSet{}))",
        "when(cal, refuse(CalibrationOwnsTest{}), when(test, by_axis(ax, g, fg, gt, sc, h, det), refuse(NoTestSet{})))",
    ),
    "cfg_field_guidance_ignored": (
        "cfg_needs_field_guidance",
        "when(fg, when(gt,",
        "when(True{}, when(gt,",
    ),
    "cfg_null_path_ignored": (
        "cfg_needs_trained_null_path",
        "when(gt, when(det,",
        "when(True{}, when(det,",
    ),
    "cfg_reads_steps": (
        "cfg_ignores_steps",
        "when(fg, when(gt,",
        "when(Bool.and(fg, sc), when(gt,",
    ),
    "nfe_step_consumer_ignored": (
        "nfe_needs_step_consumer",
        "when(sc, when(exceeds",
        "when(True{}, when(exceeds",
    ),
    "nfe_reads_guidance": (
        "nfe_ignores_guidance",
        "when(sc, when(exceeds",
        "when(Bool.and(sc, fg), when(exceeds",
    ),
    "nfe_horizon_ignored": (
        "nfe_within_horizon",
        "when(exceeds(h, g), refuse(NfeAboveHorizon{}), ",
        "when(False{}, refuse(NfeAboveHorizon{}), ",
    ),
    "horizon_off_by_one": (
        "nfe_within_horizon",
        "U32.is_lt(2, rank(v))",
        "U32.is_lt(4, rank(v))",
    ),
    "cfg_nondeterministic_admitted": (
        "nondeterministic_refuses",
        "when(gt, when(det,",
        "when(gt, when(True{},",
    ),
    "nfe_nondeterministic_admitted": (
        "nondeterministic_refuses",
        "refuse(NfeAboveHorizon{}), when(det,",
        "refuse(NfeAboveHorizon{}), when(True{},",
    ),
    "admitted_with_a_reason": (
        "reason_clear_iff_admissible",
        "when(gt, when(det, Adm{True{}, Clear{}},",
        "when(gt, when(det, Adm{True{}, Nondeterministic{}},",
    ),
    "refused_without_a_reason": (
        "reason_clear_iff_admissible",
        "Adm{False{}, w}",
        "Adm{False{}, Clear{}}",
    ),
}
