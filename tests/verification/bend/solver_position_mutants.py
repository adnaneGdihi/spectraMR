"""Planted mutations for construct/solver_position: (law, old, new) edits of its model.bend,
and (old, new) edits of ``solver_positions.py``."""

from __future__ import annotations

LAW_SET = "construct/solver_position"

_GUARD = "when(Bool.or(Bool.not(after(p)), Bool.not(trainable)), built(NotNeeded{}),"
_REPORT = "when(report, built(Detached{}), refuse(NoGradient{}))"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "domains_unchecked": (
        "a_domain_the_seat_cannot_use_refuses",
        "when(Bool.not(Bool.and(reads(p, r), gives(p, g))), refuse(WrongDomain{}),",
        "when(False{}, refuse(WrongDomain{}),",
    ),
    "initial_recon_takes_maps_without_an_image": (
        "a_domain_the_seat_cannot_use_refuses",
        "out_in(g, False{}, True{}, False{}, True{}, False{})",
        "out_in(g, False{}, True{}, True{}, True{}, False{})",
    ),
    "unknown_domain_is_known": (
        "a_domain_the_seat_cannot_use_refuses",
        "    case ReadsCoilImages{}:\n      True{}\n    case ReadsOther{}:\n      False{}",
        "    case ReadsCoilImages{}:\n      True{}\n    case ReadsOther{}:\n      True{}",
    ),
    "reference_unchecked": (
        "data_consistency_without_a_reference_refuses",
        "when(Bool.and(is_dc(p), Bool.not(ref)), refuse(NoReference{}),",
        "when(False{}, refuse(NoReference{}),",
    ),
    "slot_unchecked": (
        "data_consistency_without_a_slot_refuses",
        "when(Bool.and(is_dc(p), Bool.not(slot)), refuse(NoSlot{}),",
        "when(False{}, refuse(NoSlot{}),",
    ),
    "inputs_unchecked": (
        "an_undelivered_input_refuses",
        "when(Bool.not(inputs), refuse(MissingInput{}),",
        "when(False{}, refuse(MissingInput{}),",
    ),
    "phase_unchecked": (
        "data_without_the_phase_refuse",
        "when(Bool.not(phase), refuse(WrongPhase{}),",
        "when(False{}, refuse(WrongPhase{}),",
    ),
    "sampling_unchecked": (
        "a_sampling_the_solver_rejects_refuses",
        "when(Bool.not(sampling), refuse(WrongSampling{}), rest)",
        "rest",
    ),
    "phase_named_before_inputs": (
        "the_reason_is_the_first_broken_condition",
        "when(Bool.not(inputs), refuse(MissingInput{}),\n    when(Bool.not(phase), refuse(WrongPhase{}),",
        "when(Bool.not(phase), refuse(WrongPhase{}),\n    when(Bool.not(inputs), refuse(MissingInput{}),",
    ),
    "missing_gradient_called_a_missing_reference": (
        "the_reason_is_the_first_broken_condition",
        "when(lin, built(Exact{}), refuse(NoGradient{}))",
        "when(lin, built(Exact{}), refuse(NoReference{}))",
    ),
    "slot_asked_of_every_seat": (
        "built_iff_every_condition_holds",
        "when(Bool.and(is_dc(p), Bool.not(slot)), refuse(NoSlot{}),",
        "when(Bool.not(slot), refuse(NoSlot{}),",
    ),
    "refusal_keeps_a_gradient": (
        "a_plan_is_built_or_refused_never_both",
        "  Plan{NoGradientField{}, w}",
        "  Plan{NotNeeded{}, w}",
    ),
    "built_without_a_gradient": (
        "a_plan_is_built_or_refused_never_both",
        "  Plan{g, NoRefusalField{}}",
        "  Plan{NoGradientField{}, NoRefusalField{}}",
    ),
    "nonlinear_solver_trained_through": (
        "a_solver_not_linear_in_its_reference_is_never_trained_through",
        "when(lin, built(Exact{}), refuse(NoGradient{}))",
        "built(Exact{})",
    ),
    "report_only_admits_a_nonlinear_data_consistency": (
        "data_consistency_without_an_exact_gradient_refuses",
        "when(lin, built(Exact{}), refuse(NoGradient{}))",
        "when(lin, built(Exact{}), when(report, built(NotNeeded{}), refuse(NoGradient{})))",
    ),
    "data_consistency_detached_when_reported_only": (
        "data_consistency_is_never_detached",
        "when(lin, built(Exact{}), refuse(NoGradient{}))",
        "when(lin, built(Exact{}), when(report, built(Detached{}), refuse(NoGradient{})))",
    ),
    "report_only_takes_the_exact_gradient_away": (
        "an_exact_gradient_is_used",
        "when(lin, built(Exact{}), refuse(NoGradient{}))",
        "when(Bool.and(lin, Bool.not(report)), built(Exact{}), refuse(NoGradient{}))",
    ),
    "exact_gradient_unused": (
        "an_exact_gradient_is_used",
        "when(lin, built(Exact{}), refuse(NoGradient{}))",
        "refuse(NoGradient{})",
    ),
    "undeclared_seat_detached": ("detached_only_when_declared", _REPORT, "built(Detached{})"),
    "undeclared_seat_built_anyway": (
        "after_the_stages_an_undeclared_missing_gradient_refuses",
        _REPORT,
        "when(report, built(Detached{}), built(NotNeeded{}))",
    ),
    "gradient_dropped_in_silence": (
        "a_gradient_is_never_dropped_in_silence",
        _GUARD,
        "when(True{}, built(NotNeeded{}),",
    ),
    "report_only_lifts_every_refusal": (
        "report_only_lifts_nothing_but_the_missing_gradient",
        "by_inputs(inputs, phase, sampling, by_gradient(p, trainable, lin, report))",
        "when(report, built(Detached{}),"
        " by_inputs(inputs, phase, sampling, by_gradient(p, trainable, lin, report)))",
    ),
    "seat_before_the_network_wants_a_gradient": (
        "a_seat_before_the_network_never_asks_for_a_gradient",
        _GUARD,
        "when(Bool.not(trainable), built(NotNeeded{}),",
    ),
    "frozen_network_wants_a_gradient": (
        "a_frozen_network_never_asks_for_a_gradient",
        _GUARD,
        "when(Bool.not(after(p)), built(NotNeeded{}),",
    ),
    "coil_images_have_no_seat": (
        "every_served_class_has_a_seat",
        "    case ReadsCoilImages{}:\n      True{}\n    case ReadsOther{}:\n      False{}",
        "    case ReadsCoilImages{}:\n      False{}\n    case ReadsOther{}:\n      False{}",
    ),
    "report_only_seat_still_refused": (
        "every_served_class_has_a_seat",
        _REPORT,
        "refuse(NoGradient{})",
    ),
}

_DC = "    if position is Position.DATA_CONSISTENCY:\n        if solver.differentiable:"

#: name -> (old, new): one edit of ``seat_plan`` per route; the enumeration catches each.
PYTHON: dict[str, tuple[str, str]] = {
    "domains_unchecked": (
        "if solver.reads not in _READS[position] or solver.gives not in _GIVES[position]:",
        "if False:",
    ),
    "output_unchecked": (" or solver.gives not in _GIVES[position]", ""),
    "reference_unchecked": ("if not solver.takes_reference:", "if False:"),
    "slot_unchecked": ("if not arm.has_slot:", "if False:"),
    "inputs_unchecked": ("if not arm.inputs_delivered:", "if False:"),
    "phase_unchecked": ("if not arm.phase_kept:", "if False:"),
    "sampling_unchecked": ("if not arm.sampling_fits:", "if False:"),
    "another_reason_named": ("refusal=Refusal.MISSING_INPUT", "refusal=Refusal.WRONG_PHASE"),
    "refusal_keeps_a_gradient": (
        "SeatPlan(refusal=Refusal.NO_SLOT)",
        "SeatPlan(gradient=Gradient.EXACT, refusal=Refusal.NO_SLOT)",
    ),
    "neither_gradient_nor_refusal": ("SeatPlan(gradient=Gradient.NOT_NEEDED)", "SeatPlan()"),
    "seat_before_the_network_wants_a_gradient": (
        "if position not in AFTER_NETWORK or not arm.trainable_upstream:",
        "if not arm.trainable_upstream:",
    ),
    "frozen_network_wants_a_gradient": (
        "if position not in AFTER_NETWORK or not arm.trainable_upstream:",
        "if position not in AFTER_NETWORK:",
    ),
    "gradient_dropped_in_silence": (
        "if position not in AFTER_NETWORK or not arm.trainable_upstream:",
        "if True:",
    ),
    "nonlinear_solver_trained_through": ("        if solver.differentiable:", "        if True:"),
    "report_only_checked_before_the_gradient": (
        _DC,
        "    if arm.report_only:\n        return SeatPlan(gradient=Gradient.DETACHED)\n" + _DC,
    ),
    "undeclared_seat_detached": ("    elif arm.report_only:", "    else:"),
}

#: name -> (old, new): edits of ``solver_facts``, its tables or ``positions_of`` that the
#: checks over the installed solvers catch.
FACTS: dict[str, tuple[str, str]] = {
    "maps_alone_are_an_image": (
        'gives = "image_and_coils" if "image" in outputs else "coil_maps"',
        'gives = "image_and_coils"',
    ),
    "training_series_forgotten": ('        and "training" not in meta["arrays"],', "        ,"),
    "linear_forgotten": ('bool(meta["linear"])', "True"),
    "reference_forgotten": (
        'takes_reference="x_ref" in accepted,',
        "takes_reference=False,",
    ),
    "parameter_maps_are_images": ('gives = "parameters"', 'gives = "image"'),
    "coil_image_fits_have_no_seat": (
        'frozenset({"kspace", "image", "coil_images"})',
        'frozenset({"kspace", "image"})',
    ),
    "positions_of_an_arm_without_a_slot": (
        "ArmFacts(False, False, True, True, True, True)",
        "ArmFacts(False, False, False, True, True, True)",
    ),
}
