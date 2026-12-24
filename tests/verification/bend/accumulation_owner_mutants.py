"""Planted model mutations for wire/accumulation_owner: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "wire/accumulation_owner"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "engine_flag_ignored": (
        "engine_owned_is_one_undivided",
        "      from_steps(pick(b, r))",
        "      from_steps(pick(False{}, r))",
    ),
    "engine_still_divides": (
        "engine_owned_is_one_undivided",
        "    case True{}:\n      1n",
        "    case True{}:\n      2n",
    ),
    "executor_takes_engine_mode": (
        "executor_accumulates_the_declared_count",
        "      from_steps(pick(b, r))",
        "      from_steps(pick(True{}, r))",
    ),
    "truthy_hands_over": (
        "truthy_is_not_ownership",
        "    case Other{}:\n      Refused{}",
        "    case Other{}:\n      from_steps(pick(True{}, r))",
    ),
    # The pre-2026-12-07 behaviour: a non-bool flag fell through to the executor (Article 6).
    "truthy_falls_back_to_executor": (
        "truthy_is_not_ownership",
        "    case Other{}:\n      Refused{}",
        "    case Other{}:\n      from_steps(pick(False{}, r))",
    ),
    "absent_hands_over": (
        "absent_flag_keeps_the_executor",
        "    case Absent{}:\n      from_steps(pick(False{}, r))",
        "    case Absent{}:\n      from_steps(pick(True{}, r))",
    ),
    "absent_refused": (
        "absent_flag_keeps_the_executor",
        "    case Absent{}:\n      from_steps(pick(False{}, r))",
        "    case Absent{}:\n      Refused{}",
    ),
    "negative_unclamped": (
        "executor_accumulates_the_declared_count",
        "    case Negative{}:\n      1n",
        "    case Negative{}:\n      0n",
    ),
    "zero_unclamped": (
        "executor_accumulates_the_declared_count",
        "Nat.max(1n, n)",
        "n",
    ),
    "divides_at_one": (
        "executor_accumulates_the_declared_count",
        "Nat.is_gt(s, 1n)",
        "Nat.is_gt(s, 0n)",
    ),
}
