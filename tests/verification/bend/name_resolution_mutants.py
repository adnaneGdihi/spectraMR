"""Planted model mutations for dispatch/name_resolution: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "dispatch/name_resolution"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "miss_returns_default": (
        "no_fallback",
        "    case False{}:\n      None{}",
        "    case False{}:\n      Some{0}",
    ),
    "alias_hop_skipped": (
        "alias_one_hop",
        "pick(U32.is_eq(n, k), g, canon(n, t))",
        "pick(U32.is_eq(n, k), n, canon(n, t))",
    ),
    "target_not_checked": (
        "dangling_alias_misses",
        "found(elem(c, reg), c)",
        "found(True{}, c)",
    ),
    "raw_name_fallback": (
        "dangling_alias_misses",
        "admit(canon(n, als), reg)",
        "found(elem(canon(n, als), reg) || elem(n, reg), canon(n, als))",
    ),
    "exemption_ignored": (
        "exempt_name_not_reported",
        "keep(Bool.and(Bool.not(elem(n, exc)), other(n, c, ne)), n,",
        "keep(other(n, c, ne), n,",
    ),
    "second_name_unreported": (
        "second_name_reported",
        "keep(Bool.and(Bool.not(elem(n, exc)), other(n, c, ne)), n, scan(ne, t, exc))",
        "scan(ne, t, exc)",
    ),
    "class_not_compared": (
        "sole_name_not_reported",
        "Bool.or(Bool.and(U32.is_eq(d, c), Bool.not(",
        "Bool.or(Bool.and(True{}, Bool.not(",
    ),
    "exempt_name_counted": (
        "exempt_names_never_count",
        "drop(elem(m, exc), Entry{m, d}, nonexempt(t, exc))",
        "Con{Entry{m, d}, nonexempt(t, exc)}",
    ),
    "renames_without_alias": (
        "registered_name_is_itself",
        "    case Nil{}:\n      n",
        "    case Nil{}:\n      0",
    ),
    "unknown_name_resolves": (
        "unregistered_name_is_nothing",
        "found(elem(c, reg), c)",
        "found(True{}, c)",
    ),
}
