"""Planted model mutations for execute/reverse_dispatch: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "execute/reverse_dispatch"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route.
MODEL: dict[str, tuple[str, str, str]] = {
    "t0_runs_another_loop": (
        "each_mode_runs_one_loop",
        "MF{LReplaceFreezeDc{}, LReplaceFreezeDc{}, True{}, True{}}",
        "MF{LReplaceFreeze{}, LReplaceFreezeDc{}, True{}, True{}}",
    ),
    "unknown_mode_falls_to_additive": (
        "each_mode_runs_one_loop",
        "MF{NoLoop{}, NoLoop{}, False{}, False{}}",
        "MF{LAdditive{}, NoLoop{}, False{}, False{}}",
    ),
    "write_once_mode_freezes": (
        "frozen_loop_only_for_freezable",
        "MF{LSingleCall{}, CannotFreeze{}, False{}, False{}}",
        "MF{LSingleCall{}, LReplaceFreezeDc{}, False{}, False{}}",
    ),
    "threshold_read_under_any_mode": (
        "freeze_threshold_refuses_misuse",
        "gate(freezable_of(facts(m)), Armed{})",
        "Armed{}",
    ),
    "unreachable_threshold_armed": (
        "freeze_threshold_refuses_misuse",
        "gate(freezable_of(facts(m)), FUnreachable{})",
        "gate(freezable_of(facts(m)), Armed{})",
    ),
    "armed_freeze_ignores_the_rung": (
        "armed_freeze_follows_the_rung",
        "Runs{loop(m, reaches)}",
        "Runs{loop(m, True{})}",
    ),
    "terminal_rewrite_skipped": (
        "inert_skip_gate",
        "flip(terminal_overwrite(m, frozen, last))",
        "True{}",
    ),
    "skip_under_unconstrained": (
        "inert_skip_gate",
        "      match per_step:\n        case False{}:\n          False{}",
        "      match per_step:\n        case False{}:\n          True{}",
    ),
    "guard_clamped_as_blend": (
        "measured_ceiling_per_dc_method",
        "WF{Unbounded{}, GuardDisc{}}",
        "WF{MaxCeilMeasured{}, GuardDisc{}}",
    ),
    "unknown_writer_bounded_as_blend": (
        "measured_ceiling_per_dc_method",
        "    case WUnknown{}:\n      WF{NoBound{}, NoInvariant{}}",
        "    case WUnknown{}:\n      WF{MaxCeilMeasured{}, NoInvariant{}}",
    ),
    "wiener_unpinned": (
        "integrity_pins_every_dc_method",
        "WF{MaxCeilMeasured{}, WienerGainInv{}}",
        "WF{MaxCeilMeasured{}, NoInvariant{}}",
    ),
    "fitted_trust_ignored": (
        "invariant_follows_writer",
        "    case True{}:\n      discrepancy(i)",
        "    case True{}:\n      i",
    ),
    "step_noise_claimed_trained": (
        "sampled_operator_is_trained_or_inference_only",
        "    case StepNoise{}:\n      InferenceOnly{}",
        "    case StepNoise{}:\n      Train{}",
    ),
    "selector_reads_inference_only": (
        "selector_refuses_untrained_operators",
        "    case InferenceOnly{}:\n      True{}",
        "    case InferenceOnly{}:\n      False{}",
    ),
}
