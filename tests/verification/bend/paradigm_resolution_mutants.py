"""Planted model mutations for dispatch/paradigm_resolution: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "dispatch/paradigm_resolution"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "mode_overrides_class": (
        "conflicting_mode_refuses",
        "pick(same(sc_cls, tm_cls), sc_cls, None{})",
        "first_some(tm_cls, sc_cls)",
    ),
    "failed_class_falls_back_to_mode": (
        "conflicting_mode_refuses",
        "pick(same(sc_cls, tm_cls), sc_cls, None{})",
        "pick(same(sc_cls, tm_cls), sc_cls, tm_cls)",
    ),
    "mode_class_runs": (
        "explicit_wins",
        "    case True{}:\n      beside(tm_set, sc_cls, tm_cls)",
        "    case True{}:\n      beside(tm_set, tm_cls, tm_cls)",
    ),
    "key_without_class": (
        "key_needs_class",
        "    case None{}:\n      None{}\n    case Some{+c}:\n      first_some(sc_decl, tm_decl)",
        "    case None{}:\n      first_some(sc_decl, tm_decl)\n"
        "    case Some{+c}:\n      first_some(sc_decl, tm_decl)",
    ),
    "default_paradigm": (
        "undeclared_class_no_paradigm",
        "    case Nil{}:\n      None{}\n    case Con{+d, +t}:",
        "    case Nil{}:\n      Some{0}\n    case Con{+d, +t}:",
    ),
    "mode_key_preferred": (
        "drop_is_safe",
        "first_some(sc_decl, tm_decl)",
        "first_some(tm_decl, sc_decl)",
    ),
    "invented_key": (
        "no_invented_key",
        "first_some(sc_decl, tm_decl)",
        "first_some(sc_decl, first_some(tm_decl, Some{0}))",
    ),
}
