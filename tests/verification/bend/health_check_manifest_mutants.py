"""Planted model mutations for dispatch/health_check_manifest: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "dispatch/health_check_manifest"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "repeat_unseen": (
        "no_check_runs_twice",
        "Bool.or(elem(h, t), runs_twice(t))",
        "runs_twice(t)",
    ),
    "orphan_unseen": (
        "every_check_runs_or_is_allowlisted",
        "Bool.or(Bool.and(Bool.not(elem(h, calls)), Bool.not(elem(h, inert))), orphan(t, inert, calls))",
        "orphan(t, inert, calls)",
    ),
    "allowlist_ignored": (
        "every_check_runs_or_is_allowlisted",
        "Bool.and(Bool.not(elem(h, calls)), Bool.not(elem(h, inert)))",
        "Bool.not(elem(h, calls))",
    ),
    "unknown_call_admitted": (
        "only_defined_checks_run",
        "Bool.or(Bool.not(elem(h, defined)), unknown(t, defined))",
        "unknown(t, defined)",
    ),
    "allowlisted_call_admitted": (
        "an_allowlisted_check_neither_runs_nor_outlives_its_method",
        "Bool.or(elem(h, calls), Bool.not(elem(h, defined)))",
        "Bool.not(elem(h, defined))",
    ),
    "allowlist_outlives_method": (
        "an_allowlisted_check_neither_runs_nor_outlives_its_method",
        "Bool.or(elem(h, calls), Bool.not(elem(h, defined)))",
        "elem(h, calls)",
    ),
    "order_ignored": (
        "calls_follow_the_manifest",
        "Bool.and(U32.is_eq(h, k), same_order(t, u))",
        "same_order(t, u)",
    ),
    "manifest_prefix_admitted": (
        "calls_follow_the_manifest",
        "        case Con{+k, +u}:\n          False{}",
        "        case Con{+k, +u}:\n          True{}",
    ),
    "renamed_name_admitted": (
        "every_emitted_name_is_ledgered",
        "outside(emitted, ledger)",
        "outside(emitted, emitted)",
    ),
    "dropped_name_admitted": (
        "every_ledgered_name_is_emitted",
        "outside(ledger, emitted)",
        "outside(ledger, ledger)",
    ),
    "fatal_read_from_ledger": (
        "every_fatal_name_is_emitted",
        "outside(fatal, emitted)",
        "outside(fatal, ledger)",
    ),
    "fatal_unchecked": (
        "every_fatal_name_is_emitted",
        "outside(fatal, emitted)",
        "False{}",
    ),
}
