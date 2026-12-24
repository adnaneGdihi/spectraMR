"""Planted model mutations for execute/diffusion_dc_application: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "execute/diffusion_dc_application"

_FINISH = "Ran{r, both(f, both(pt, both(meas, mask))), f, both(f, both(clip, meas))}"
_ROUTE = "route(gdc, ops, layer, meas, mask, shape_ok, clip, cdiff, pt)"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route.
MODEL: dict[str, tuple[str, str, str]] = {
    "dc_applied_when_generator_dc_is_off": (
        "no_mechanism_when_generator_dc_is_off",
        "    case False{}:\n      Went{NoDc{}, False{}}\n    case True{}:\n      match ops:",
        "    case False{}:\n      layer_route(layer, meas, mask, shape_ok)\n    case True{}:\n      match ops:",
    ),
    "generator_dc_off_hands_the_flag_on": (
        "no_mechanism_when_generator_dc_is_off",
        "      Went{NoDc{}, False{}}",
        "      Went{NoDc{}, True{}}",
    ),
    "layer_and_operators_both_applied": (
        "never_both_mechanisms",
        "          Went{CallOps{}, False{}}\n\ndef ops_passthrough",
        "          Went{Both{}, False{}}\n\ndef ops_passthrough",
    ),
    "layer_still_runs_under_the_operators": (
        "call_operators_replace_the_layer",
        "          ops_route(clip, cdiff, pt, meas, mask)\n        case False{}:\n          layer_route(layer, meas, mask, shape_ok)",
        "          layer_route(layer, meas, mask, shape_ok)\n        case False{}:\n          layer_route(layer, meas, mask, shape_ok)",
    ),
    "operators_hand_generator_dc_on": (
        "call_operators_leave_no_passthrough_or_clip",
        "          Went{CallOps{}, False{}}\n\ndef ops_passthrough",
        "          Went{CallOps{}, True{}}\n\ndef ops_passthrough",
    ),
    "passthrough_ignores_generator_dc": (
        "generator_dc_off_applies_nothing",
        _FINISH,
        "Ran{r, both(pt, both(meas, mask)), f, both(f, both(clip, meas))}",
    ),
    "clip_runs_after_the_operators": (
        "call_operators_leave_no_passthrough_or_clip",
        _FINISH,
        "Ran{r, both(f, both(pt, both(meas, mask))), f, both(clip, meas)}",
    ),
    "clip_runs_without_a_measurement": (
        "passthrough_and_clip_need_the_measurement",
        _FINISH,
        "Ran{r, both(f, both(pt, both(meas, mask))), f, both(f, clip)}",
    ),
    "misaligned_inputs_skip_silently": (
        "misaligned_inputs_refuse",
        "    case False{}:\n      Stopped{KShape{}}",
        "    case False{}:\n      Went{NoDc{}, True{}}",
    ),
    "aligned_inputs_are_not_applied": (
        "the_layer_applies_to_aligned_inputs",
        "    case True{}:\n      Went{LayerDc{}, True{}}",
        "    case True{}:\n      Went{NoDc{}, True{}}",
    ),
    "operators_run_beside_a_passthrough": (
        "operators_with_a_passthrough_refuse",
        "    case True{}:\n      Stopped{KPassthroughOps{}}",
        "    case True{}:\n      ops_inputs(meas, mask)",
    ),
    "operators_run_with_a_diverging_clip": (
        "operators_with_a_diverging_clip_refuse",
        "        case True{}:\n          Stopped{KClipDiffers{}}",
        "        case True{}:\n          ops_passthrough(pt, meas, mask)",
    ),
    "operators_run_without_a_measurement": (
        "operators_need_a_measurement",
        "      Stopped{KOpsInputs{}}\n    case True{}:\n      match mask:",
        "      Went{CallOps{}, False{}}\n    case True{}:\n      match mask:",
    ),
    "operators_run_without_a_mask": (
        "operators_need_a_mask",
        "          Stopped{KOpsInputs{}}\n        case True{}:\n          Went{CallOps{}, False{}}",
        "          Went{CallOps{}, False{}}\n        case True{}:\n          Went{CallOps{}, False{}}",
    ),
    "guard_passes_a_missing_measurement": (
        "training_dc_without_measurement_refuses",
        "    case False{}:\n      Block{KNoMeasurement{}}",
        "    case False{}:\n      Pass{}",
    ),
    "guard_passes_a_clip_without_a_measurement": (
        "training_clip_without_measurement_refuses",
        "          declared_needs(meas, False{}, mask)",
        "          Pass{}",
    ),
    "guard_passes_a_missing_mask": (
        "training_dc_without_mask_refuses",
        "            case False{}:\n              Block{KNoMask{}}",
        "            case False{}:\n              Pass{}",
    ),
    "guard_refuses_a_forward_declaring_nothing": (
        "training_declaring_nothing_passes",
        "        case False{}:\n          Pass{}\n\n# Evaluation with",
        "        case False{}:\n          declared_needs(meas, False{}, mask)\n\n# Evaluation with",
    ),
    "eval_skips_where_production_refuses": (
        "eval_consuming_backbone_without_measurement_refuses",
        "        case False{}:\n          Block{KEvalNoMeasurement{}}",
        "        case False{}:\n          Pass{}",
    ),
    "guard_runs_after_the_route": (
        "forward_refuses_what_the_guard_refuses",
        "    case Block{+k}:\n      Refused{k}\n    case Pass{}:",
        f"    case Block{{+k}}:\n      finish({_ROUTE}, clip, meas, mask, pt)\n    case Pass{{}}:",
    ),
    "inference_only_operator_trained": (
        "inference_only_operator_is_not_trained",
        "either(env, either(proj, trust))",
        "either(env, either(proj, either(trust, noise)))",
    ),
    "operators_trained_without_the_flag": (
        "ops_none_without_the_flag",
        "  both(tr, both(cold, trainable(env, proj, trust, noise)))",
        "  both(cold, trainable(env, proj, trust, noise))",
    ),
    "operators_trained_under_another_sampler": (
        "ops_none_without_cold_mri",
        "  both(tr, both(cold, trainable(env, proj, trust, noise)))",
        "  both(tr, trainable(env, proj, trust, noise))",
    ),
    "hard_mask_inverted": (
        "hard_pins_the_measurement_at_the_mask",
        "Pinned{Measurement{}, Prediction{}}",
        "Pinned{Prediction{}, Measurement{}}",
    ),
    "layer_gets_the_prediction_as_measurement": (
        "a_layer_receives_the_original_measurement_and_mask",
        "Delegated{Measurement{}, Acquired{}}",
        "Delegated{Prediction{}, Acquired{}}",
    ),
    "layer_gets_a_substituted_mask": (
        "a_layer_receives_the_original_measurement_and_mask",
        "Delegated{Measurement{}, Acquired{}}",
        "Delegated{Measurement{}, Other{}}",
    ),
    "missing_layer_falls_back_to_hard": (
        "a_missing_layer_refuses",
        "      SRefused{KNoLayer{}}",
        "      Pinned{Measurement{}, Prediction{}}",
    ),
    "unconstrained_still_applies_dc": (
        "unconstrained_leaves_the_estimate",
        "    case True{}:\n      Skipped{}",
        "    case True{}:\n      sampler_dc(hard, layer)",
    ),
    "observed_step_skips_per_step_dc": (
        "per_step_observed_step_is_the_sampler_step",
        "    case False{}:\n      sampler_dc(hard, layer)",
        "    case False{}:\n      Skipped{}",
    ),
    # Evaluation no longer skips in silence (owner decision 2026-11-26).
    "eval_layer_skipped_without_a_mask": (
        "eval_layer_without_a_mask_refuses",
        "              match mask:\n                case False{}:\n                  Block{KEvalLayerInputs{}}",
        "              match mask:\n                case False{}:\n                  Pass{}",
    ),
    "eval_layer_skipped_without_a_measurement": (
        "eval_layer_without_a_measurement_refuses",
        "            case False{}:\n              Block{KEvalLayerInputs{}}\n            case True{}:\n              match mask:",
        "            case False{}:\n              Pass{}\n            case True{}:\n              match mask:",
    ),
    "eval_refuses_with_generator_dc_off": (
        "eval_with_generator_dc_off_passes",
        "        case False{}:\n          Pass{}\n        case True{}:\n          match meas:\n            case False{}:\n              Block{KEvalLayerInputs{}}",
        "        case False{}:\n          Block{KEvalLayerInputs{}}\n        case True{}:\n          match meas:\n            case False{}:\n              Block{KEvalLayerInputs{}}",
    ),
    "eval_refuses_without_a_layer": (
        "eval_without_a_layer_passes_for_other_backbones",
        "def eval_layer(+layer: Bool, +gdc: Bool, +meas: Bool, +mask: Bool) -> Gd:\n  match layer:\n    case False{}:\n      Pass{}",
        "def eval_layer(+layer: Bool, +gdc: Bool, +meas: Bool, +mask: Bool) -> Gd:\n  match layer:\n    case False{}:\n      Block{KEvalLayerInputs{}}",
    ),
    "passthrough_unpinned_without_the_measurement_or_mask": (
        "a_declared_passthrough_refuses_without_the_measurement",
        "pick(both(f, both(pt, flip(both(meas, mask)))), Refused{KPassthroughInputs{}},",
        "pick(False{}, Refused{KPassthroughInputs{}},",
    ),
    "passthrough_unpinned_without_the_mask": (
        "a_declared_passthrough_refuses_without_the_mask",
        "pick(both(f, both(pt, flip(both(meas, mask)))), Refused{KPassthroughInputs{}},",
        "pick(both(f, both(pt, flip(meas))), Refused{KPassthroughInputs{}},",
    ),
    "passthrough_refuses_with_generator_dc_off": (
        "the_samplers_model_call_never_runs_the_generators_dc",
        "pick(both(f, both(pt, flip(both(meas, mask)))), Refused{KPassthroughInputs{}},",
        "pick(both(pt, flip(both(meas, mask))), Refused{KPassthroughInputs{}},",
    ),
    # The sampler's model call and the generator's entry.
    "denoise_keeps_generator_dc_on": (
        "the_samplers_model_call_never_runs_the_generators_dc",
        "  forward(False{}, layer, clip, consumes, False{}, ops, consumes, True{}, shape_ok, cdiff, pt)",
        "  forward(False{}, layer, clip, consumes, True{}, ops, consumes, True{}, shape_ok, cdiff, pt)",
    ),
    "denoise_never_passes_the_measurement": (
        "the_samplers_model_call_never_runs_the_generators_dc",
        "  forward(False{}, layer, clip, consumes, False{}, ops, consumes, True{}, shape_ok, cdiff, pt)",
        "  forward(False{}, layer, clip, consumes, False{}, ops, False{}, True{}, shape_ok, cdiff, pt)",
    ),
    "a_sampler_owning_dc_keeps_generator_dc": (
        "a_sampler_that_owns_dc_turns_generator_dc_off",
        "  both(gdc, flip(owns))",
        "  gdc",
    ),
    "the_entry_ignores_the_caller": (
        "a_caller_that_owns_no_dc_leaves_generator_dc",
        "  both(gdc, flip(owns))",
        "  flip(owns)",
    ),
}
