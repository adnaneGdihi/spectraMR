"""Planted model mutations for declare/target_composition: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "declare/target_composition"

_AOR = "Bool.and(is_aor(v), "
#: same_repetition, from the model's own helpers: a stack-reading mode that is not rep_pair.
_SAME = "Bool.and(reads_stack(t), Bool.not(is_rep_pair(t)))"
_NOT_SAME = f"Bool.not({_SAME})"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "train_rep_pair_without_loo_admitted": (
        "rep_pair_training_without_leave_one_out_refused",
        "[Bool.and(is_rep_pair(t), Bool.not(loo)), ",
        "[False{}, ",
    ),
    "val_rep_pair_without_loo_admitted": (
        "rep_pair_validation_without_leave_one_out_refused",
        "Bool.and(val_is_rep_pair(v), Bool.not(loo))",
        "False{}",
    ),
    "random_outside_m4raw_admitted": (
        "outside_the_gate_dev_decides",
        "Bool.and(rnd, Bool.not(m4))",
        "False{}",
    ),
    "random_outside_its_modes_admitted": (
        "random_input_outside_its_modes_refused",
        "Bool.and(rnd, Bool.not(random_mode(t)))",
        "False{}",
    ),
    "random_mean_with_loo_admitted": (
        "outside_the_gate_dev_decides",
        "Bool.and(rnd, Bool.and(is_pam(t), loo))",
        "False{}",
    ),
    "random_pair_with_n2n_admitted": (
        "random_pair_with_n2n_refused",
        "Bool.and(rnd, Bool.and(reads_stack(t), n2n))",
        "False{}",
    ),
    "random_without_repetitions_admitted": (
        "outside_the_gate_dev_decides",
        "Bool.and(rnd, Bool.not(reps))",
        "False{}",
    ),
    "random_cross_contrast_admitted": (
        "outside_the_gate_dev_decides",
        "Bool.and(rnd, Bool.not(single))",
        "False{}",
    ),
    "random_with_coil_maps_admitted": (
        "outside_the_gate_dev_decides",
        "Bool.and(rnd, maps)",
        "False{}",
    ),
    "random_pair_still_retired": (
        "random_pair_admitted_when_well_formed",
        "    case RepPair{}:\n      True{}\n    case SameRepetition{}:\n      True{}\n    case ComplexMean{}:\n      False{}\n    case R2R",
        "    case RepPair{}:\n      False{}\n    case SameRepetition{}:\n      True{}\n    case ComplexMean{}:\n      False{}\n    case R2R",
    ),
    "random_same_repetition_still_retired": (
        "random_same_repetition_admitted_when_well_formed",
        "    case PhaseAlignedMean{}:\n      True{}\n    case RepPair{}:\n      True{}\n    case SameRepetition{}:\n      True{}\n",
        "    case PhaseAlignedMean{}:\n      True{}\n    case RepPair{}:\n      True{}\n    case SameRepetition{}:\n      False{}\n",
    ),
    "random_same_repetition_with_leave_one_out_refused": (
        "random_same_repetition_admitted_when_well_formed",
        "Bool.and(rnd, Bool.and(is_pam(t), loo))",
        f"Bool.and(rnd, Bool.and(Bool.or(is_pam(t), {_SAME}), loo))",
    ),
    "all_other_reps_refused_for_random_same_repetition": (
        "random_same_repetition_admitted_when_well_formed",
        _AOR + "n2n)",
        f"{_AOR}Bool.or(n2n, Bool.and(rnd, {_SAME})))",
    ),
    "random_same_repetition_with_n2n_admitted": (
        "random_same_repetition_with_n2n_refused",
        "Bool.and(rnd, Bool.and(reads_stack(t), n2n))",
        "Bool.and(rnd, Bool.and(is_rep_pair(t), n2n))",
    ),
    "random_same_repetition_without_repetitions_admitted": (
        "random_same_repetition_without_repetitions_refused",
        "Bool.and(rnd, Bool.not(reps))",
        f"Bool.and(rnd, Bool.and({_NOT_SAME}, Bool.not(reps)))",
    ),
    "random_same_repetition_cross_contrast_admitted": (
        "random_same_repetition_cross_contrast_refused",
        "Bool.and(rnd, Bool.not(single))",
        f"Bool.and(rnd, Bool.and({_NOT_SAME}, Bool.not(single)))",
    ),
    "random_same_repetition_with_coil_maps_admitted": (
        "random_same_repetition_with_coil_maps_refused",
        "Bool.and(rnd, maps)",
        f"Bool.and(rnd, Bool.and({_NOT_SAME}, maps))",
    ),
    "random_same_repetition_outside_m4raw_admitted": (
        "random_same_repetition_outside_m4raw_refused",
        "Bool.and(rnd, Bool.not(m4))",
        f"Bool.and(rnd, Bool.and({_NOT_SAME}, Bool.not(m4)))",
    ),
    "all_other_reps_without_loo_admitted": (
        "all_other_reps_without_leave_one_out_refused",
        _AOR + "Bool.not(loo))",
        "False{}",
    ),
    "all_other_reps_with_n2n_admitted": (
        "all_other_reps_with_n2n_refused",
        _AOR + "n2n)",
        "False{}",
    ),
    "all_other_reps_without_repetitions_admitted": (
        "all_other_reps_without_repetitions_refused",
        _AOR + "Bool.not(reps))",
        "False{}",
    ),
    "all_other_reps_cross_contrast_admitted": (
        "all_other_reps_cross_contrast_refused",
        _AOR + "Bool.not(single))",
        "False{}",
    ),
    "all_other_reps_outside_m4raw_admitted": (
        "all_other_reps_outside_m4raw_refused",
        _AOR + "Bool.not(m4))",
        "False{}",
    ),
    "all_other_reps_coil_combine_admitted": (
        "all_other_reps_coil_combine_refused",
        _AOR + "combines(c))",
        "False{}",
    ),
    "all_other_reps_flatten_refused": (
        "all_other_reps_admitted_unless_coils_combine",
        "    case CFlatten{}:\n      False{}",
        "    case CFlatten{}:\n      True{}",
    ),
    "pair_code_off_by_one": (
        "pair_code_is_a_bijection_of_three",
        "bump(Nat.is_ge(r, k))",
        "bump(Nat.is_gt(r, k))",
    ),
    "pair_code_never_out_of_range": (
        "pair_code_out_of_range_refused",
        "when_pair(Nat.is_lt(u, Nat.mul(n, Nat.sub(n, 1n)))",
        "when_pair(True{}",
    ),
    "drawn_target_ignored": (
        "drawn_target_is_served",
        "Nat.sub(j, bump(Nat.is_gt(j, k)))",
        "0n",
    ),
    "target_is_the_input": (
        "target_never_contains_the_input",
        "Served{k, nth(others(n, k), position(s, k)), ",
        "Served{k, Rep{k}, ",
    ),
    "second_reference_repeats_the_first": (
        "validation_targets_are_every_other_repetition",
        "when_ref(Nat.is_ge(n, 3n), nth(others(n, k), 1n), Zeroed{})",
        "when_ref(Nat.is_ge(n, 3n), nth(others(n, k), 0n), Zeroed{})",
    ),
    "heldout_a_is_the_target": (
        "heldout_does_not_depend_on_the_target",
        "when_ref(held, last(others(n, k)), Unpublished{})",
        "when_ref(held, nth(others(n, k), 0n), Unpublished{})",
    ),
    "single_repetition_served": (
        "single_repetition_group_skipped",
        "when_served(Nat.is_lt(n, 2n), Skipped{}",
        "when_served(Nat.is_lt(n, 1n), Skipped{}",
    ),
    "same_repetition_target_is_not_the_input": (
        "same_repetition_serves_the_drawn_repetition_as_input_and_target",
        "Served{r, Rep{r}, Unpublished{}, Unpublished{}, Unpublished{}}",
        "Served{r, Rep{0n}, Unpublished{}, Unpublished{}, Unpublished{}}",
    ),
    "same_repetition_publishes_a_reference": (
        "same_repetition_serves_the_drawn_repetition_as_input_and_target",
        "Served{r, Rep{r}, Unpublished{}, Unpublished{}, Unpublished{}}",
        "Served{r, Rep{r}, Rep{r}, Unpublished{}, Unpublished{}}",
    ),
    "validation_substitutes": (
        "validation_never_substitutes_a_group",
        "    case Validation{}:\n      False{}",
        "    case Validation{}:\n      True{}",
    ),
}
