"""One owner for the M4Raw input/target composition rules (P16).

Legal compositions stay legal (the 8 ``rep_pair`` + ``first`` arms, the 135
``phase_aligned_mean`` + ``random`` arms); refusals are new only where the
composition is new.
"""

from __future__ import annotations

import pytest

from spectramr.config.schemas.target_composition_rules import (
    ALL_OTHER_REPS,
    TargetCompositionFacts,
    input_repetition_refusals,
    target_composition_refusals,
)

_PAIR = {"target_mode": "rep_pair", "nex_target_exclude_input": True}
_SAME_REP = {
    "target_mode": "same_repetition",
    "input_repetition": "random",
    "nex_target_exclude_input": True,
}


@pytest.mark.parametrize(
    "facts",
    [
        TargetCompositionFacts(**_PAIR),  # rep_pair + first (n2n_b, conex_r2, rep_ei, ...)
        TargetCompositionFacts(target_mode="phase_aligned_mean", input_repetition="random"),
        TargetCompositionFacts(**_PAIR, input_repetition="random"),
        TargetCompositionFacts(**_PAIR, input_repetition="random", val_target_mode=ALL_OTHER_REPS),
        TargetCompositionFacts(
            target_mode="r2r", **{"nex_target_exclude_input": True}, val_target_mode=ALL_OTHER_REPS
        ),
        TargetCompositionFacts(**_PAIR, n2n_pairing="random_pair"),
        # The k-space filling cohort: every repetition trains, validation scores rep 0
        # against every other repetition.
        TargetCompositionFacts(**_SAME_REP, val_target_mode=ALL_OTHER_REPS),
        TargetCompositionFacts(target_mode="same_repetition", input_repetition="random"),
    ],
)
def test_legal_compositions_pass(facts) -> None:
    assert target_composition_refusals(facts) == []


@pytest.mark.parametrize(
    ("facts", "fragment"),
    [
        (TargetCompositionFacts(target_mode="rep_pair"), "target_mode='rep_pair'"),
        (
            TargetCompositionFacts(target_mode="phase_aligned_mean", val_target_mode="rep_pair"),
            "val_target_mode='rep_pair'",
        ),
        (
            TargetCompositionFacts(target_mode="complex_mean", input_repetition="random"),
            "not phase_aligned_mean",
        ),
        (
            TargetCompositionFacts(
                target_mode="phase_aligned_mean",
                input_repetition="random",
                nex_target_exclude_input=True,
            ),
            "leave-one-out",
        ),
        (
            TargetCompositionFacts(**_PAIR, input_repetition="random", n2n_pairing="random_pair"),
            "n2n_pairing",
        ),
        (
            TargetCompositionFacts(**_PAIR, input_repetition="random", has_coil_maps=True),
            "coil maps",
        ),
        (
            TargetCompositionFacts(
                target_mode="phase_aligned_mean", val_target_mode=ALL_OTHER_REPS
            ),
            "nex_target_exclude_input",
        ),
        (
            TargetCompositionFacts(
                **_PAIR, n2n_pairing="random_pair", val_target_mode=ALL_OTHER_REPS
            ),
            "n2n_pairing",
        ),
        (
            TargetCompositionFacts(**_PAIR, single_contrast=False, val_target_mode=ALL_OTHER_REPS),
            "cross-contrast",
        ),
        (
            TargetCompositionFacts(
                **_PAIR, coil_processing_mode="rss", val_target_mode=ALL_OTHER_REPS
            ),
            "coils.processing_mode='rss'",
        ),
        # Neighbours of the same_repetition + random combination stay refused.
        (TargetCompositionFacts(**_SAME_REP, n2n_pairing="random_pair"), "n2n_pairing"),
        (TargetCompositionFacts(**_SAME_REP, use_repetitions=False), "use_repetitions=False"),
        (TargetCompositionFacts(**_SAME_REP, single_contrast=False), "cross-contrast"),
        (TargetCompositionFacts(**_SAME_REP, has_coil_maps=True), "coil maps"),
        (TargetCompositionFacts(**_SAME_REP, dataset_type="kspace"), "one acquisition per slice"),
        (
            TargetCompositionFacts(**_SAME_REP, val_target_mode=ALL_OTHER_REPS, coil_processing_mode="rss"),
            "coils.processing_mode='rss'",
        ),
        (
            TargetCompositionFacts(
                target_mode="same_repetition",
                input_repetition="random",
                val_target_mode=ALL_OTHER_REPS,
            ),
            "nex_target_exclude_input",
        ),
        (TargetCompositionFacts(target_mode="r2r", input_repetition="random"), "not phase_aligned"),
        (
            TargetCompositionFacts(target_mode="nullspace_r2r", input_repetition="random"),
            "not phase_aligned",
        ),
    ],
)
def test_illegal_compositions_are_refused(facts, fragment) -> None:
    refusals = target_composition_refusals(facts)
    assert refusals and any(fragment in r for r in refusals), refusals


def test_first_has_no_input_repetition_refusals() -> None:
    facts = TargetCompositionFacts(target_mode="complex_mean", use_repetitions=False)
    assert input_repetition_refusals(facts) == []
