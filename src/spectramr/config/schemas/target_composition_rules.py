"""Which M4Raw input/target compositions are legal: one owner for the schema and the loader.

The schema validator (``DataConfigSchema``) and the dataset
(``validate_input_repetition``) both ask :func:`target_composition_refusals`, so the
YAML check and the construction check cannot drift apart. Each refusal is a reason
string; an empty list means the composition is legal.

Rules:

* ``input_repetition: random`` is honoured under ``phase_aligned_mean`` without
  leave-one-out (the input rotates, the mean is re-aligned to it) and under
  ``rep_pair`` with leave-one-out and no ``n2n_pairing`` (an ordered pair ``(k, j != k)``
  is drawn), and under ``same_repetition`` (one repetition is drawn and is also the
  target; ``nex_target_exclude_input`` is then read by the validation split only). It
  needs repetitions loaded, the single-contrast route and no coil maps.
* ``rep_pair`` on either split needs ``nex_target_exclude_input: true``.
* ``val_target_mode: all_other_reps`` (input fixed at repetition 0, scored against
  every other repetition) needs leave-one-out, no ``n2n_pairing``, repetitions loaded
  and the single-contrast route.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ALL_OTHER_REPS",
    "RANDOM_INPUT_TARGET_MODES",
    "TargetCompositionFacts",
    "input_repetition_refusals",
    "target_composition_refusals",
]

#: The validation mode that publishes ``target`` and ``target_alt`` for input repetition 0.
ALL_OTHER_REPS = "all_other_reps"

#: Target modes under which ``input_repetition: random`` is read.
RANDOM_INPUT_TARGET_MODES: frozenset[str] = frozenset(
    {"phase_aligned_mean", "rep_pair", "same_repetition"}
)


@dataclass(frozen=True)
class TargetCompositionFacts:
    """The knobs that decide one split's (or one arm's) input/target composition.

    ``val_target_mode`` is ``None`` when the caller describes a single split (the
    dataset) or when validation serves the training mode.
    """

    target_mode: str
    input_repetition: str = "first"
    nex_target_exclude_input: bool = False
    n2n_pairing: str | None = None
    use_repetitions: bool = True
    single_contrast: bool = True
    has_coil_maps: bool = False
    dataset_type: str = "m4raw"
    val_target_mode: str | None = None
    coil_processing_mode: str = "none"


def input_repetition_refusals(f: TargetCompositionFacts) -> list[str]:
    """The reasons ``f.input_repetition`` would go unread; empty for ``first``."""
    if f.input_repetition == "first":
        return []
    reasons = []
    if f.dataset_type != "m4raw":
        reasons.append(f"dataset_type={f.dataset_type!r} has one acquisition per slice")
    if f.target_mode not in RANDOM_INPUT_TARGET_MODES:
        reasons.append(
            f"target_mode={f.target_mode!r} is not phase_aligned_mean, rep_pair or same_repetition "
            f"(needs one of {sorted(RANDOM_INPUT_TARGET_MODES)})"
        )
    if f.target_mode == "phase_aligned_mean" and f.nex_target_exclude_input:
        reasons.append("the leave-one-out mean excludes repetition 0, not the drawn input")
    if f.target_mode in ("rep_pair", "same_repetition") and f.n2n_pairing is not None:
        reasons.append(
            f"n2n_pairing={f.n2n_pairing!r} serves a repetition stack, so the drawn "
            "repetition is unread"
        )
    if not f.use_repetitions:
        reasons.append("use_repetitions=False loads repetition 0 only")
    if not f.single_contrast:
        reasons.append("the cross-contrast route serves repetition 0 of each contrast")
    if f.has_coil_maps:
        reasons.append("coil maps sit in repetition 0's coil phase frame")
    return [f"input_repetition='random' is not honoured: {r}" for r in reasons]


def _all_other_reps_refusals(f: TargetCompositionFacts) -> list[str]:
    reasons = []
    if not f.nex_target_exclude_input:
        reasons.append("it needs nex_target_exclude_input: true (no target may contain the input)")
    if f.n2n_pairing is not None:
        reasons.append(f"n2n_pairing={f.n2n_pairing!r} is a training-only repetition stack")
    if not f.use_repetitions:
        reasons.append("use_repetitions=False loads repetition 0 only")
    if not f.single_contrast:
        reasons.append("the cross-contrast route publishes no target_alt")
    if f.dataset_type != "m4raw":
        reasons.append(f"dataset_type={f.dataset_type!r} has no repetitions")
    if f.coil_processing_mode not in ("none", "flatten"):
        # As for heldout_*: the validation coil transforms rewrite target, not target_alt.
        reasons.append(
            f"coils.processing_mode={f.coil_processing_mode!r} combines or compresses the "
            "coils of target but not of target_alt; use 'none' or 'flatten'"
        )
    return [f"val_target_mode={ALL_OTHER_REPS!r} is invalid here: {r}" for r in reasons]


def target_composition_refusals(facts: TargetCompositionFacts) -> list[str]:
    """Every reason ``facts`` is an illegal composition; empty when it is legal."""
    refusals: list[str] = []
    for key, mode in (
        ("target_mode", facts.target_mode),
        ("val_target_mode", facts.val_target_mode),
    ):
        if mode == "rep_pair" and not facts.nex_target_exclude_input:
            refusals.append(
                f"data.{key}='rep_pair' is the leave-one-out pair by definition (the target "
                "is another repetition than the input); declare "
                "data.nex_target_exclude_input: true with it"
            )
    refusals += input_repetition_refusals(facts)
    if facts.val_target_mode == ALL_OTHER_REPS:
        refusals += _all_other_reps_refusals(facts)
    return refusals
