"""Planted model mutations for construct/acquired_budget: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "construct/acquired_budget"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    # The pre-P6 budget: round(kept * n_acq / n) per rung, with no top-down lift.
    "plain_rounding": (
        "distinct_rungs_strictly_decrease",
        "      max(r, Nat.add(nat_if(d), b))\n    case False{}:\n      r",
        "      r\n    case False{}:\n      r",
    ),
    # Lifted to the next rung but not above it: distinct rungs may share a count.
    "lift_without_step": (
        "distinct_rungs_strictly_decrease",
        "max(r, Nat.add(nat_if(d), b))",
        "max(r, b)",
    ),
    "lift_ignores_next_rung": (
        "budget_non_increasing",
        "max(r, Nat.add(nat_if(d), b))",
        "max(r, Nat.add(nat_if(d), 0n))",
    ),
    # Python's round() half-up instead of torch.round's half to even.
    "half_up_rounding": (
        "model_is_spec",
        "(q + U32.mod(q, 2) : U32)",
        "(q + 1 : U32)",
    ),
    "core_check_dropped": (
        "admitted_ladder_holds_core_and_fits",
        "Bool.and(Nat.is_le(1n+n_core, last(bs)), Nat.is_le(first(bs), a))",
        "Nat.is_le(first(bs), a)",
    ),
    # The pre-fix admission: a top rung that keeps the core alone (#1069).
    "core_alone_admitted": (
        "admitted_ladder_holds_core_and_fits",
        "Nat.is_le(1n+n_core, last(bs))",
        "Nat.is_le(n_core, last(bs))",
    ),
    "acquired_cap_dropped": (
        "admitted_ladder_holds_core_and_fits",
        "Bool.and(Nat.is_le(1n+n_core, last(bs)), Nat.is_le(first(bs), a))",
        "Nat.is_le(1n+n_core, last(bs))",
    ),
    # Ranking the full grid: an unacquired line spends budget and is "kept".
    "unacquired_line_kept": (
        "rung_keeps_acquired_lines_only",
        "  match acq b:\n    case True{} 1n+p:\n      True{}\n    case _ _:\n      False{}",
        "  match b:\n    case 1n+p:\n      True{}\n    case 0n:\n      False{}",
    ),
    "budget_not_spent": (
        "rung_keeps_its_budget",
        "    case True{} 1n+p:\n      p\n",
        "    case True{} 1n+p:\n      1n+p\n",
    ),
    # An acquired line within budget is never kept: the core is cut.
    "core_skipped": (
        "rung_keeps_the_core",
        "    case True{} 1n+p:\n      True{}\n",
        "    case True{} 1n+p:\n      U32.is_eq(0, 1)\n",
    ),
    "budget_spent_twice": (
        "rung_keeps_its_budget",
        "kept(acq, b) <> select(rest, left(acq, b))",
        "kept(acq, b) <> select(rest, left(acq, left(acq, b)))",
    ),
    # Only the b-th acquired line is kept: a sparser rung is not inside a denser one.
    "rungs_disjoint": (
        "rungs_nest",
        "    case True{} 1n+p:\n      True{}\n",
        "    case True{} 1n+p:\n      Nat.is_eq(p, 0n)\n",
    ),
    # The pre-P6 `line_dim is None` gate: a 2-D grid family ranked its full grid.
    "grid_family_bypassed": (
        "budget_counts_over_the_acquired_support",
        "    case GridFamily{}:\n      Bins{}",
        "    case GridFamily{}:\n      NoSupport{}",
    ),
    "identity_rung_ignored": (
        "floor_is_zero_iff_identity_or_undersampled",
        "  match identity:\n    case True{}:\n      0n",
        "  match identity:\n    case True{}:\n      1n",
    ),
    "undersampled_floor_one": (
        "floor_is_zero_iff_identity_or_undersampled",
        "        case True{}:\n          0n\n        case False{}:\n          1n",
        "        case True{}:\n          1n\n        case False{}:\n          1n",
    ),
    # The pre-#535 `high = max(2, high)`: the floor's range could be empty.
    "range_floor_dropped": (
        "range_refused_iff_empty",
        "  min(tt, max(2n+tl, c))",
        "  min(tt, max(2n, c))",
    ),
    "empty_range_drawn": (
        "range_refused_iff_empty",
        "  Bool.not(Nat.is_le(h, tl))",
        "  True{}",
    ),
    # The pre-fix draw: high = max(floor + 2, cap) passed T on a two-step horizon.
    "horizon_exceeded": (
        "draws_stay_below_the_horizon",
        "  min(tt, max(2n+tl, c))",
        "  max(2n+tl, c)",
    ),
    # The pre-fix cap: max(floor + 2, 2, ramp) passed T on a two-step horizon.
    "cap_above_horizon": (
        "cap_within_floor_and_horizon",
        "  min(tt, max(2n+tl, max(2n, min(tt, raw))))",
        "  max(2n+tl, max(2n, min(tt, raw)))",
    ),
    "cap_inverted": (
        "cap_is_monotone",
        "max(2n+tl, max(2n, min(tt, raw)))",
        "max(2n+tl, max(2n, Nat.sub(tt, raw)))",
    ),
    # int(ratio * K) without the clamp: t = T - 1 lands one past the last rung.
    "last_rung_overflows": (
        "rung_index_bijective_iff_one_rung_per_timestep",
        "U32.min(U32.div((U32.min(t, (tt - 1 : U32)) * k : U32), (tt - 1 : U32)), (k - 1 : U32))",
        "U32.div((U32.min(t, (tt - 1 : U32)) * k : U32), (tt - 1 : U32))",
    ),
}
