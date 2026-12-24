"""Planted model mutations for dispatch/spatial_rank: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "dispatch/spatial_rank"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "explicit_ignored": (
        "explicit_contradiction_refuses",
        "when(explicit, when(U32.is_eq(d, n), Runs{n}, Refused{}), Runs{n})",
        "Runs{n}",
    ),
    "default_overrides_registry": (
        "implicit_default_defers_to_registry",
        "when(explicit, when(U32.is_eq(d, n), Runs{n}, Refused{}), Runs{n})",
        "when(explicit, when(U32.is_eq(d, n), Runs{n}, Refused{}), Runs{d})",
    ),
    "agreement_refused": (
        "agreeing_rank_runs",
        "when(explicit, when(U32.is_eq(d, n), Runs{n}, Refused{}), Runs{n})",
        "when(explicit, when(U32.is_eq(d, n), Refused{}, Runs{n}), Runs{n})",
    ),
    "multi_rank_unchecked": (
        "multi_rank_nonmember_refuses",
        "when(elem(d, ns), Runs{d}, Refused{})",
        "Runs{d}",
    ),
    "multi_rank_refuses_members": (
        "multi_rank_member_runs",
        "when(elem(d, ns), Runs{d}, Refused{})",
        "Refused{}",
    ),
    "unannotated_default": (
        "unannotated_takes_yaml",
        "    case Unannotated{}:\n      Runs{d}",
        "    case Unannotated{}:\n      Runs{2}",
    ),
    "member_runs_another_rank": (
        "model_is_spec",
        "when(elem(d, ns), Runs{d}, Refused{})",
        "when(elem(d, ns), Runs{1}, Refused{})",
    ),
}
