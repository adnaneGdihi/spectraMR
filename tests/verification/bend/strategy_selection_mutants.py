"""Planted model mutations for dispatch/strategy_selection: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "dispatch/strategy_selection"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "explicit_falls_back_to_mode": (
        "explicit_wins",
        "    case Some{+s}:\n      beside(tm, agree, load(s, tbl, ok, plug, pok, imp))",
        "    case Some{+s}:\n      beside(tm, agree, or_else(elem(s, tbl) || elem(s, plug)"
        " || elem(s, imp), load(s, tbl, ok, plug, pok, imp), by_mode(tm, tbl, ok)))",
    ),
    "plugin_shadows_table": (
        "table_outranks_plugin",
        "or_else(elem(s, tbl), table_hit(s, ok), or_else(elem(s, plug), plugin_hit(s, pok),",
        "or_else(elem(s, plug), plugin_hit(s, pok), or_else(elem(s, tbl), table_hit(s, ok),",
    ),
    "mode_accepts_unknown": (
        "unknown_training_mode_refuses",
        "or_else(elem(m, tbl), table_hit(m, ok), Refused{})",
        "ByTable{m}",
    ),
    "table_falls_through": (
        "table_key_never_falls_through",
        "table_hit(s, ok), or_else(elem(s, plug), plugin_hit(s, pok),",
        "or_else(elem(s, ok), ByTable{s}, or_else(elem(s, plug), plugin_hit(s, pok), Refused{})),"
        " or_else(elem(s, plug), plugin_hit(s, pok),",
    ),
    "default_strategy": (
        "nothing_declared_refuses",
        "    case None{}:\n      Refused{}",
        "    case None{}:\n      ByTable{0}",
    ),
    "import_unchecked": (
        "unknown_strategy_class_refuses",
        "or_else(elem(s, imp), ByPath{s}, Refused{})",
        "ByPath{s}",
    ),
    "plugin_import_unchecked": (
        "plugin_needs_import",
        "or_else(elem(s, pok), ByPlugin{s}, Refused{})",
        "ByPlugin{s}",
    ),
    "conflicting_mode_ignored": (
        "conflicting_mode_refuses",
        "or_else(agree, p, Refused{})",
        "p",
    ),
}
