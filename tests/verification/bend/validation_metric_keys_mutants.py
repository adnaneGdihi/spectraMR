"""Planted model mutations for measure/validation_metric_keys: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "measure/validation_metric_keys"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "rung_flag_ignored_when_off": (
        "no_rungs_emits_each_declared_metric_bare",
        "    case False{}:\n      bare(p, ds)",
        "    case False{}:\n      ladder(p, ds, ls)",
    ),
    "rung_flag_ignored_when_on": (
        "rungs_emit_the_declared_ladder_only",
        "    case True{}:\n      ladder(p, ds, ls)",
        "    case True{}:\n      bare(p, ds)",
    ),
    "undeclared_metric_added": (
        "no_rungs_emits_each_declared_metric_bare",
        "    case False{}:\n      bare(p, ds)",
        "    case False{}:\n      Name{p, 0, Bare{}} <> bare(p, ds)",
    ),
    "cascade_mean_dropped": (
        "rungs_emit_the_declared_ladder_only",
        "rungs_then(p, m, h <> t, Name{p, m, Mean{}} <> rest)",
        "rungs_then(p, m, h <> t, rest)",
    ),
    "ladder_ignored": (
        "rungs_emit_the_declared_ladder_only",
        "Name{p, m, Rung{h}} <> rungs_then(p, m, t, rest)",
        "Name{p, m, Rung{2}} <> rungs_then(p, m, t, rest)",
    ),
    "rungs_also_emit_bare": (
        "rungs_emit_the_declared_ladder_only",
        "per_metric(p, h, ls, ladder(p, t, ls))",
        "Name{p, h, Bare{}} <> per_metric(p, h, ls, ladder(p, t, ls))",
    ),
    "bare_monitor_reads_easiest_rung": (
        "bare_monitor_never_reads_a_rung",
        "Name{p, m, f} <> unprefixed(p, m, f, [])",
        "Name{p, m, f} <> unprefixed(p, m, f, [Name{p, m, Rung{2}}])",
    ),
    "exact_spelling_not_first": (
        "emitted_monitor_reads_itself",
        "Name{p, m, f} <> unprefixed(p, m, f, [])",
        "unprefixed(p, m, f, Name{p, m, f} <> [])",
    ),
    "prefix_strip_dropped": (
        "val_prefix_is_a_namespace",
        "      Name{False{}, m, f} <> rest",
        "      rest",
    ),
    "equality_ignores_prefix": (
        "val_prefix_is_a_namespace",
        "Bool.and(bool_eq(p, q), ",
        "Bool.and(True{}, ",
    ),
    "cascade_strip_reads_the_bare_key": (
        "monitor_reads_only_its_own_key",
        "      Name{False{}, m, f} <> rest",
        "      Name{False{}, m, Bare{}} <> rest",
    ),
    "val_strip_runs_one_way": (
        "monitor_resolves_iff_its_key_is_emitted",
        "      Name{True{}, m, f} <> rest",
        "      rest",
    ),
}
