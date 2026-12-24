"""The per-call operators of the bounded reverse loops, and the train-equals-sample rule.

Every operator the sampler applies to an estimate is also in the training forward, or is
declared inference-only, and validation output that went through an inference-only operator
is not read by the checkpoint selector (owner decision 2026-11-22). Proven in
``verification/bend/execute/reverse_dispatch``.

The training forward runs the operators through the sampler's own per-call pipeline
(``reverse_hooks.call_operators``) on a host built with :func:`training_overrides`, so the
placement below is what that host actually runs, not a second list of it.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.physics.data_consistency import DISABLED_DC_METHOD
from spectramr.models.diffusion.reverse_physics import ReversePhysics

#: Every per-call operator the bounded reverse loops apply to an estimate, with whether the
#: training forward applies it too (``train``) or only the sampler does (``inference_only``).
#: The selector refuses validation output that went through an ``inference_only`` operator.
SAMPLER_OPERATORS: dict[str, str] = {
    "data_consistency": "train",
    "decay_envelope": "train",
    "projection": "train",
    "fitted_trust": "train",
    "step_noise": "inference_only",
}
VALID_OPERATOR_PLACEMENTS: frozenset[str] = frozenset({"train", "inference_only"})

#: The sampler kwargs that switch each ``inference_only`` operator off in the training host.
INFERENCE_ONLY_OFF: dict[str, dict[str, Any]] = {"step_noise": {"sampler_sigma": 0.0}}

#: What the generator forward applies when it is built without ``train_reverse_operators``.
ALWAYS_TRAINED: frozenset[str] = frozenset({"data_consistency"})


def engaged_operators(
    physics: ReversePhysics, dc_method: str, sampler_sigma: float
) -> frozenset[str]:
    """The :data:`SAMPLER_OPERATORS` a sampler resolved to ``physics`` applies on each call."""
    engaged = {
        "data_consistency": physics.reverse_dc == "per_step" and dc_method != DISABLED_DC_METHOD,
        "decay_envelope": physics.decay_envelope != "off",
        "projection": physics.projection != "none",
        "fitted_trust": physics.dc_trust == "fitted_decay",
        "step_noise": float(sampler_sigma) > 0.0,
    }
    return frozenset(op for op, on in engaged.items() if on)


def trained_operators(operators_in_training: bool = True) -> frozenset[str]:
    """The operators the training forward applies: every ``train`` one when it runs the
    per-call pipeline (``train_reverse_operators``), else :data:`ALWAYS_TRAINED`."""
    if not operators_in_training:
        return ALWAYS_TRAINED
    return frozenset(op for op, place in SAMPLER_OPERATORS.items() if place == "train")


def training_overrides() -> dict[str, Any]:
    """The sampler kwargs of the training host: every ``inference_only`` operator off."""
    off = {op for op, place in SAMPLER_OPERATORS.items() if place == "inference_only"}
    missing = off - INFERENCE_ONLY_OFF.keys()
    if missing:
        raise ValueError(f"inference-only operators {sorted(missing)} have no training switch.")
    return {k: v for op in sorted(off) for k, v in INFERENCE_ONLY_OFF[op].items()}


def inference_only_operators(
    engaged: frozenset[str], trained: frozenset[str] | None = None
) -> frozenset[str]:
    """The engaged operators outside ``trained`` (default: the pipeline's); an unknown one raises."""
    unknown = engaged - SAMPLER_OPERATORS.keys()
    if unknown:
        raise ValueError(f"sampler operators {sorted(unknown)} have no declared placement.")
    trained = trained_operators() if trained is None else trained
    return frozenset(engaged - trained)


def refuse_inference_only_for_selection(
    engaged: frozenset[str], trained: frozenset[str] | None = None
) -> None:
    """Raise when validation output, which the checkpoint selector reads, went through an
    operator the training forward never applies (the train-equals-sample rule)."""
    only = inference_only_operators(engaged, trained)
    if only:
        raise ValueError(
            f"the reverse sampler applies {sorted(only)}, which the training forward never "
            "applies, so validation would score a different model than the one trained and "
            "the checkpoint selector would rank on it. Turn them off for training runs "
            "(e.g. sampler_sigma: 0) and apply them only at inference."
        )


__all__ = [
    "ALWAYS_TRAINED",
    "INFERENCE_ONLY_OFF",
    "SAMPLER_OPERATORS",
    "VALID_OPERATOR_PLACEMENTS",
    "engaged_operators",
    "inference_only_operators",
    "refuse_inference_only_for_selection",
    "trained_operators",
    "training_overrides",
]
