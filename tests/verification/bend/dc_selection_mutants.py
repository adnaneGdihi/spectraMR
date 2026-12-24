"""Planted model mutations for construct/dc_selection: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "construct/dc_selection"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "disabled_ignored": (
        "disabled_builds_nothing",
        "when(on, resolve(d, dflt, own, lg, s, rad, tgt, wb, og), Off{})",
        "resolve(d, dflt, own, lg, s, rad, tgt, wb, og)",
    ),
    "no_dc_spelling_builds_default": (
        "disabled_builds_nothing",
        "    case NoDc{}:\n      Off{}",
        "    case NoDc{}:\n      chosen(dflt, own, lg, s, rad, tgt, wb, og)",
    ),
    "bad_source_ignored": (
        "disabled_builds_nothing",
        "when(src_known(s), when(on,",
        "when(True{}, when(on,",
    ),
    "unknown_falls_to_default": (
        "unknown_method_refused",
        "    case Declared{+m}:\n      chosen(m, own, lg, s, rad, tgt, wb, og)",
        "    case Declared{+m}:\n      when(known(m), chosen(m, own, lg, s, rad, tgt, wb, og"
        "), chosen(dflt, own, lg, s, rad, tgt, wb, og))",
    ),
    "declared_replaced_by_default": (
        "declared_method_is_built",
        "    case Declared{+m}:\n      chosen(m, own, lg, s, rad, tgt, wb, og)",
        "    case Declared{+m}:\n      chosen(dflt, own, lg, s, rad, tgt, wb, og)",
    ),
    "undeclared_hard_coded": (
        "default_only_when_undeclared",
        "    case Undeclared{}:\n      chosen(dflt, own, lg, s, rad, tgt, wb, og)",
        "    case Undeclared{}:\n      chosen(Hard{}, own, lg, s, rad, tgt, wb, og)",
    ),
    "owner_admits_any_method": (
        "backbone_owner_admits_only_hard",
        "when(is_hard(m), ByBackbone{}, NotHard{})",
        "ByBackbone{}",
    ),
    "owner_ignored": (
        "backbone_owner_admits_only_hard",
        "when(own, when(is_hard(m), ByBackbone{}, NotHard{}), knob(",
        "when(False{}, when(is_hard(m), ByBackbone{}, NotHard{}), knob(",
    ),
    "log_gate_dropped": (
        "blend_needs_log_state",
        "when(Bool.and(blends(m), unset(lg)), NeedsLogState{},",
        "when(False{}, NeedsLogState{},",
    ),
    "hard_demands_log_state": (
        "blend_needs_log_state",
        "    case Hard{}:\n      False{}\n    case Soft{}:\n      True{}",
        "    case Hard{}:\n      True{}\n    case Soft{}:\n      True{}",
    ),
    "guard_basis_swapped": (
        "guard_basis_follows_source",
        "    case Whitened{}:\n      IdentityBasis{}",
        "    case Whitened{}:\n      CommittedBasis{}",
    ),
    "guard_admits_estimate": (
        "guard_needs_supplied_sigma",
        "when(supplies(s), when(rad,",
        "when(src_known(s), when(rad,",
    ),
    "guard_admits_log": (
        "guard_refuses_log",
        "when(logged(lg), GuardLogged{}, Builds{Guard{}, guard_basis(s)})",
        "Builds{Guard{}, guard_basis(s)}",
    ),
    "guard_radius_not_required": (
        "model_is_spec",
        "when(rad, when(logged(lg), GuardLogged{}, Builds{Guard{}, guard_basis(s)}), Gua"
        "rdNoRadius{})",
        "when(logged(lg), GuardLogged{}, Builds{Guard{}, guard_basis(s)})",
    ),
    "fsdc_without_target": (
        "model_is_spec",
        "when(tgt, Builds{TargetAware{}, NoBasis{}}, NoTarget{})",
        "Builds{TargetAware{}, NoBasis{}}",
    ),
    "wiener_knob_read_by_any_method": (
        "wiener_trust_knob_needs_wiener",
        "when(is_wiener(m), build(m, s, lg, rad, tgt), BetaUnread{})",
        "build(m, s, lg, rad, tgt)",
    ),
    "non_bool_knob_admitted": (
        "wiener_trust_knob_needs_wiener",
        "    case WbBad{}:\n      BetaNotBool{}",
        "    case WbBad{}:\n      build(m, s, lg, rad, tgt)",
    ),
    "off_grid_method_built_on_grid": (
        "off_grid_method_refused_on_grid",
        "when(off_grid_method(m), when(og, p, OffGridOnGrid{}), when(og, GridOnOffGrid{}, p))",
        "when(off_grid_method(m), p, when(og, GridOnOffGrid{}, p))",
    ),
    "grid_method_built_off_grid": (
        "grid_method_refused_off_grid",
        "when(off_grid_method(m), when(og, p, OffGridOnGrid{}), when(og, GridOnOffGrid{}, p))",
        "when(off_grid_method(m), when(og, p, OffGridOnGrid{}), p)",
    ),
    "off_grid_method_lowered_to_unknown": (
        "off_grid_method_is_built",
        "    case Guard{}:\n      True{}\n    case NufftSample{}:\n      True{}\n\ndef blends",
        "    case Guard{}:\n      True{}\n    case NufftSample{}:\n      False{}\n\ndef blends",
    ),
    "off_grid_basis_from_the_grid_rule": (
        "off_grid_method_is_built",
        "Builds{NufftSample{}, NoBasis{}}\n    case Unknown{}:",
        "Builds{NufftSample{}, guard_basis(s)}\n    case Unknown{}:",
    ),
}
