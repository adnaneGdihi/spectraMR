"""Planted Python mutants for test_bend_kspace_line_saliency_admission: (old, new) edits.

LAUNCH and BATCH edits apply once to infrastructure/training/kspace_line_saliency_admission.py,
ADAPTER edits to kspace_line_saliency_settings.py: one per row of each table, and one per
fact the adapter reads.
"""

from __future__ import annotations

_TPI = "if test_pass_infer and not validate_only:"
_ENS = '("ensemble", not ensemble),'
_FCR = '("full_coil_reference", not full_coil_reference),'
_MASK = '("mask_absent", mask_present),'
_FULL = '("full_kspace_absent", full_kspace_present),'
_PARTIAL = 'return Admission(admitted=True, key="addone_reference_mismatch")'

LAUNCH: dict[str, tuple[str, str]] = {
    "world_size_unchecked": ("if world_size < 1:", "if world_size < 0:"),
    "sanity_check_ignored": ("if sanity_check:", "if False:"),
    "multi_rank_first": (
        "if sanity_check:",
        'if world_size > 1:\n        return _refuse("multi_rank")\n    if sanity_check:',
    ),
    "no_test_set_ignored": ("if not test_set_declared:", "if False:"),
    "deferred_test_pass_ignored": (_TPI, "if False:"),
    "validate_only_ignored": (_TPI, "if test_pass_infer:"),
    "multi_rank_admitted": ("if world_size > 1:", "if False:"),
    "unknown_forward_admitted": ("if forward_kind not in FORWARD_KINDS:", "if False:"),
    "undeclared_forward_admitted": ('if forward_kind == "undeclared":', "if False:"),
    "sampler_seam_ignored": ('("sampler_seam_absent", sampler_line_seam),', ""),
    "sampler_ensemble_ignored": (_ENS, ""),
    "sampler_full_coil_ignored": (_FCR, ""),
    "sampler_rung_ignored": ('("cascade_rung_off_ladder", cascade_rung_on_ladder),', ""),
    "sampler_rows_swapped": (_ENS + "\n            " + _FCR, _FCR + "\n            " + _ENS),
    "single_reads_sampler_rows": ('if forward_kind == "sampler":', "if True:"),
    "kspace_input_ignored": ("if not loader_serves_kspace:", "if False:"),
    "undeclared_axis_passed_on": ("if phase_encode_axis is None:", "if False:"),
    "axis_zero_admitted": (
        "bool) or phase_encode_axis not in (-1, -2):",
        "bool) or phase_encode_axis not in (-1, -2, 0):",
    ),
    "undeclared_mask_passed_on": ("if mask_line_dim is None:", "if False:"),
    "mask_axis_mismatch_admitted": ("if mask_line_dim != phase_encode_axis:", "if False:"),
    "multislice_ignored": ('("multislice", multislice),', ""),
    "adapters_ignored": ('("adapters", adapters),', ""),
    "recorrupted_inference_ignored": ('("recorrupted_inference", recorrupted_inference),', ""),
    "coil_manifold_projection_ignored": (
        '("coil_manifold_projection", coil_manifold_projection),',
        "",
    ),
    "compile_ignored": ('("compile", compile_),', ""),
    "admitted_with_a_reason": (
        "_ADMIT = Admission(admitted=True, key=None)",
        '_ADMIT = Admission(admitted=True, key="compile")',
    ),
}

BATCH: dict[str, tuple[str, str]] = {
    "mask_absent_ignored": (_MASK, ""),
    "full_kspace_absent_ignored": (_FULL, ""),
    "layout_mismatch_ignored": ('("layout_mismatch", layouts_match),', ""),
    "line_mask_ignored": ('("not_a_line_mask", line_mask),', ""),
    "rung_unusable_ignored": ('("rung_unusable", rung_usable),', ""),
    "nondeterminism_ignored": ('("nondeterministic", deterministic),', ""),
    "batch_rows_swapped": (_MASK + "\n        " + _FULL, _FULL + "\n        " + _MASK),
    "addone_on_mismatched_reference": ("if not reference_matches:", "if False:"),
    "mismatch_refuses_dropone": (_PARTIAL, _PARTIAL.replace("admitted=True", "admitted=False")),
}

ADAPTER: dict[str, tuple[str, str]] = {
    "test_set_unread": ("test_set_declared=declares_test_set(config)", "test_set_declared=True"),
    "test_pass_unread": (
        'test_pass_infer=data.source.test_pass == "infer"',
        "test_pass_infer=False",
    ),
    "validate_only_dropped": ("validate_only=validate_only,", "validate_only=False,"),
    "seam_unread": (
        'getattr(strategy, "kspace_line_saliency_sampler_seam", False) is True',
        "True",
    ),
    "ensemble_misread": (
        "int(validation.sampling.ensemble_samples) > 1",
        "int(validation.sampling.ensemble_samples) > 4",
    ),
    "full_coil_reference_misread": (
        'getattr(coils, "eval_keep_reference", None) == "full"',
        'getattr(coils, "eval_keep_reference", None) == "kept"',
    ),
    "rung_unread": (
        "cascade_rung_on_ladder=not sampler or _rung_on_ladder(config, knob.cascade_rung)",
        "cascade_rung_on_ladder=True",
    ),
    "kspace_unread": (
        "loader_serves_kspace=loader_serves_kspace(config)",
        "loader_serves_kspace=True",
    ),
    "axis_unread": ("phase_encode_axis=axis,", "phase_encode_axis=-1,"),
    "mask_dim_taken_from_axis": (
        "line_dim = LINE_AXIS_DIM[line_axis_for(direction, axis)]",
        "line_dim = axis",
    ),
    "multislice_unread": ("multislice=bool(data.multislice_enabled)", "multislice=False"),
    "adapters_misread": (
        "bool(adapters.pre_model or adapters.post_model or adapters.pre_loss_target)",
        "bool(adapters.post_model)",
    ),
    "recorrupted_inference_unread": (
        "recorrupted_inference=scoring.recorrupted_inference is not None",
        "recorrupted_inference=False",
    ),
    "coil_manifold_projection_unread": (
        "coil_manifold_projection=bool(scoring.coil_manifold_projection)",
        "coil_manifold_projection=False",
    ),
    "compile_unread": ("compile_=bool(config.optimization.compile.enabled)", "compile_=False"),
}

LAW_SET = "wire/kspace_line_saliency_admission"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "world_size_unchecked": (
        "admitted_iff_spec",
        "    case WZero{}:\n      refuse(WorldSize{})",
        "    case WZero{}:\n      admit()",
    ),
    "sanity_ignored": (
        "sanity_check_refuses",
        "when(sanity, refuse(SanityCheck{}), when(test, when(Bool.and(tpi, Bool.not(vo)), refuse(TestPassInfer{}), by_forward(",
        "when(False{}, refuse(SanityCheck{}), when(test, when(Bool.and(tpi, Bool.not(vo)), refuse(TestPassInfer{}), by_forward(",
    ),
    "no_test_set_ignored": (
        "no_test_set_refuses",
        "when(test, when(Bool.and(tpi, Bool.not(vo)), refuse(TestPassInfer{}), by_forward(",
        "when(True{}, when(Bool.and(tpi, Bool.not(vo)), refuse(TestPassInfer{}), by_forward(",
    ),
    "deferred_test_pass_ignored": (
        "deferred_test_pass_refuses",
        "when(Bool.and(tpi, Bool.not(vo)), refuse(TestPassInfer{}), by_forward(",
        "when(False{}, refuse(TestPassInfer{}), by_forward(",
    ),
    "validate_only_ignored": (
        "admitted_iff_spec",
        "when(Bool.and(tpi, Bool.not(vo)), refuse(TestPassInfer{}), by_forward(",
        "when(tpi, refuse(TestPassInfer{}), by_forward(",
    ),
    "multi_rank_admitted": (
        "multi_rank_never_admitted",
        "refuse(TestPassInfer{}), refuse(MultiRank{}))",
        "refuse(TestPassInfer{}), by_forward(fwd, seam, ens, fcr, rung, measured(ks, axis, line, ms, ad, rec, cmp, comp)))",
    ),
    "undeclared_forward_admitted": (
        "undeclared_forward_refuses",
        "    case Undeclared{}:\n      refuse(StrategyUndeclared{})",
        "    case Undeclared{}:\n      rest",
    ),
    "unknown_forward_admitted": (
        "unknown_forward_refuses",
        "    case FwdOther{}:\n      refuse(ForwardUnknown{})",
        "    case FwdOther{}:\n      rest",
    ),
    "sampler_seam_ignored": (
        "sampler_without_seam_refuses",
        "when(seam, ",
        "when(True{}, ",
    ),
    "sampler_ensemble_ignored": (
        "sampler_ensemble_refuses",
        "when(ens, refuse(Ensemble{}), ",
        "when(False{}, refuse(Ensemble{}), ",
    ),
    "sampler_full_coil_ignored": (
        "sampler_full_coil_reference_refuses",
        "when(fcr, refuse(FullCoilReference{}), ",
        "when(False{}, refuse(FullCoilReference{}), ",
    ),
    "sampler_rung_ignored": (
        "sampler_rung_off_ladder_refuses",
        "when(rung, rest, refuse(CascadeRungOffLadder{}))",
        "rest",
    ),
    "sampler_rows_swapped": (
        "reason_is_first_match",
        "when(ens, refuse(Ensemble{}), when(fcr, refuse(FullCoilReference{}), ",
        "when(fcr, refuse(FullCoilReference{}), when(ens, refuse(Ensemble{}), ",
    ),
    "single_reads_a_sampler_row": (
        "sampler_rows_read_only_under_sampler",
        "    case Single{}:\n      rest",
        "    case Single{}:\n      when(ens, refuse(Ensemble{}), rest)",
    ),
    "kspace_input_ignored": (
        "loader_must_serve_kspace",
        "refuse(InputNotKspace{})",
        "admit()",
    ),
    "undeclared_axis_admitted": (
        "admitted_axis_agrees_with_mask",
        "        case ANone{}:\n          refuse(AxisUndeclared{})",
        "        case ANone{}:\n          line_on(line, True{}, tail(ms, ad, rec, cmp, comp))",
    ),
    "invalid_axis_admitted": (
        "admitted_axis_agrees_with_mask",
        "        case AxisOther{}:\n          refuse(AxisInvalid{})",
        "        case AxisOther{}:\n          line_on(line, True{}, tail(ms, ad, rec, cmp, comp))",
    ),
    "undeclared_mask_direction_admitted": (
        "admitted_axis_agrees_with_mask",
        "    case LNone{}:\n      refuse(MaskDirectionUndeclared{})",
        "    case LNone{}:\n      rest",
    ),
    "readout_mask_admitted_on_axis_m1": (
        "admitted_axis_agrees_with_mask",
        "when(want_m1, rest, refuse(MaskNotOnPeAxis{}))",
        "rest",
    ),
    "readout_mask_admitted_on_axis_m2": (
        "admitted_axis_agrees_with_mask",
        "when(want_m1, refuse(MaskNotOnPeAxis{}), rest)",
        "rest",
    ),
    "multislice_ignored": (
        "multislice_refuses",
        "when(ms, refuse(Multislice{}), ",
        "when(False{}, refuse(Multislice{}), ",
    ),
    "adapters_ignored": (
        "adapters_refuse",
        "when(ad, refuse(Adapters{}), ",
        "when(False{}, refuse(Adapters{}), ",
    ),
    "recorrupted_inference_ignored": (
        "recorrupted_inference_refuses",
        "when(rec, refuse(RecorruptedInference{}), ",
        "when(False{}, refuse(RecorruptedInference{}), ",
    ),
    "coil_manifold_projection_ignored": (
        "coil_manifold_projection_refuses",
        "when(cmp, refuse(CoilManifoldProjection{}), ",
        "when(False{}, refuse(CoilManifoldProjection{}), ",
    ),
    "compile_ignored": (
        "compile_refuses",
        "when(comp, refuse(Compile{}), ",
        "when(False{}, refuse(Compile{}), ",
    ),
    "admitted_with_a_reason": (
        "reason_clear_iff_admissible",
        "Adm{True{}, Clear{}}",
        "Adm{True{}, Compile{}}",
    ),
    "refused_without_a_reason": (
        "reason_clear_iff_admissible",
        "Adm{False{}, w}",
        "Adm{False{}, Clear{}}",
    ),
    "mask_absent_ignored": (
        "dropone_runs_iff_slice_admitted",
        "bwhen(mp, ",
        "bwhen(True{}, ",
    ),
    "full_kspace_absent_ignored": (
        "dropone_runs_iff_slice_admitted",
        "bwhen(fp, ",
        "bwhen(True{}, ",
    ),
    "layout_mismatch_ignored": (
        "dropone_runs_iff_slice_admitted",
        "bwhen(lay, ",
        "bwhen(True{}, ",
    ),
    "line_mask_ignored": (
        "dropone_runs_iff_slice_admitted",
        "bwhen(lm, ",
        "bwhen(True{}, ",
    ),
    "rung_unusable_ignored": (
        "dropone_runs_iff_slice_admitted",
        "bwhen(ru, ",
        "bwhen(True{}, ",
    ),
    "nondeterminism_ignored": (
        "dropone_runs_iff_slice_admitted",
        "bwhen(det, ",
        "bwhen(True{}, ",
    ),
    "addone_on_mismatched_reference": (
        "addone_never_with_mismatched_reference",
        "bwhen(ref, Both{}, DropOnly{})",
        "Both{}",
    ),
    "mismatch_drops_dropone": (
        "dropone_runs_iff_slice_admitted",
        "bwhen(ref, Both{}, DropOnly{})",
        "bwhen(ref, Both{}, BRefused{Nondeterministic{}})",
    ),
    "addone_never_runs": (
        "addone_runs_iff_slice_admitted_and_reference_matches",
        "bwhen(ref, Both{}, DropOnly{})",
        "DropOnly{}",
    ),
    "batch_reason_misnamed": (
        "batch_is_spec",
        "BRefused{LayoutMismatch{}}",
        "BRefused{MaskAbsent{}}",
    ),
}
