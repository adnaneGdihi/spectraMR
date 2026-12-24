"""Whether a declared ``validation.sampling.sweep`` may run on this run's strategy.

The decision is one pure function of plain values (no torch, no I/O), so it can be modelled
and proved on its own; :func:`sweep_admission_from_run` is the one adapter from the run's
settings and built strategy to its arguments. A declared sweep that is refused raises at
launch (:func:`refuse_sampler_sweep_at_launch`), before the first training step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr.config.schemas.sampler_sweep import GRID_REASONS, sweep_grid_refusal

from .sampler_sweep import SweepFacts, sweep_facts_of

__all__ = [
    "REASONS",
    "Admission",
    "refuse_sampler_sweep_at_launch",
    "sampler_sweep_admission",
    "sweep_admission_from_run",
]

#: One reason per refused shape, keyed for the differential tests; each names its config key.
REASONS: dict[str, str] = {
    **GRID_REASONS,
    "no_test_set": "the arm declares no held-out test set (data.source.test_index_path)",
    "calibration_owns_test": (
        "the strategy scores the test split with its calibration certificate, not a metric pass"
    ),
    "cfg_not_field_guided": (
        "axis=cfg sets the classifier-free guidance scale, which only the "
        "field_guided_diffusion strategy's validation sampler reads"
    ),
    "cfg_null_path_untrained": (
        "training.field_guided_diffusion.guidance_prob=0 trains no null-field path, so a "
        "guidance scale is undefined"
    ),
    "no_step_parameter": (
        "axis=nfe: the validation sampler this arm resolves takes no step count (a single "
        "forward, `generate()`, a posterior sampler, a fixed score-SDE engine, or a latent "
        "sample() without a step parameter)"
    ),
    "nfe_above_horizon": (
        "axis=nfe: a value exceeds the largest step count the sampler takes as a plain NFE "
        "(the diffusion horizon; one below it for the pixel-epsilon sampler, whose "
        "full-horizon chain is ancestral DDPM, not a longer DDIM)"
    ),
    "nondeterministic": (
        "the validation sampler draws unseeded noise (cold sampler_sigma > 0 without "
        "sampler_seed), so points would differ by their draws, not by the swept argument"
    ),
}


@dataclass(frozen=True)
class Admission:
    """The verdict: ``reason`` is None iff admitted."""

    admitted: bool
    reason: str | None
    key: str | None = None


_ADMIT = Admission(admitted=True, reason=None)


def _refuse(key: str) -> Admission:
    return Admission(admitted=False, reason=REASONS[key], key=key)


def sampler_sweep_admission(
    *,
    axis: str,
    values: tuple[float, ...],
    test_set_declared: bool,
    calibration_owns_test: bool,
    field_guided: bool,
    guidance_trained: bool,
    step_consumer: str | None,
    max_nfe: int | None,
    deterministic: bool,
) -> Admission:
    """Admit or refuse a sampler sweep. The first matching row decides:

    ====  =======================  =====================================================
    row   key                      refused when
    ====  =======================  =====================================================
    1-7   grid (``GRID_REASONS``)  ``sweep_grid_refusal(axis, values)`` names a key:
                                   unknown_axis, empty_grid, non_finite, below_one,
                                   duplicate, not_increasing, nfe_not_integer
    8     no_test_set              not ``test_set_declared``
    9     calibration_owns_test    ``calibration_owns_test``
    10    cfg_not_field_guided     axis == cfg and not ``field_guided``
    11    cfg_null_path_untrained  axis == cfg and not ``guidance_trained``
    12    no_step_parameter        axis == nfe and ``step_consumer`` is None
    13    nfe_above_horizon        axis == nfe, ``max_nfe`` known, max(values) > it
    14    nondeterministic         not ``deterministic``
    --    (admitted)               otherwise
    ====  =======================  =====================================================

    ``field_guided`` and ``guidance_trained`` are read only under cfg; ``step_consumer``
    and ``max_nfe`` only under nfe. Whether the test pass runs in THIS invocation
    (a sanity run skips it; ``data.source.test_pass=infer`` defers it to ``spectramr infer
    --test-split``) is not a row: the sweep runs only inside the test pass, and the
    admission is checked at every launch so a misdeclared sweep fails at smoke time.
    """
    grid = sweep_grid_refusal(axis, values)
    if grid is not None:
        return _refuse(grid)
    for key, refused in (
        ("no_test_set", not test_set_declared),
        ("calibration_owns_test", calibration_owns_test),
    ):
        if refused:
            return _refuse(key)
    if axis == "cfg":
        if not field_guided:
            return _refuse("cfg_not_field_guided")
        if not guidance_trained:
            return _refuse("cfg_null_path_untrained")
    else:
        if step_consumer is None:
            return _refuse("no_step_parameter")
        if max_nfe is not None and max(values) > max_nfe:
            return _refuse("nfe_above_horizon")
    if not deterministic:
        return _refuse("nondeterministic")
    return _ADMIT


def sweep_admission_from_run(config: Any, strategy: Any) -> Admission | None:
    """The decision for the run's settings and built strategy; ``None`` when no sweep is declared."""
    from spectramr.infrastructure.builders.directors.test_split import declares_test_set

    validation = getattr(config, "validation", None)
    sweep = validation.sampling.sweep if validation is not None else None
    if sweep is None:
        return None
    facts: SweepFacts = sweep_facts_of(strategy)
    return sampler_sweep_admission(
        axis=sweep.axis,
        values=tuple(float(v) for v in sweep.values),
        test_set_declared=declares_test_set(config),
        calibration_owns_test=getattr(strategy, "calibration_needs_test_loader", False) is True,
        field_guided=facts.field_guided,
        guidance_trained=facts.guidance_trained,
        step_consumer=facts.step_consumer,
        max_nfe=facts.max_nfe,
        deterministic=facts.deterministic,
    )


def refuse_sampler_sweep_at_launch(
    config: Any, strategy: Any, *, is_sanity_check: bool, validate_only: bool
) -> dict[str, Any] | None:
    """Raise on a declared but refused sweep; the provenance stamp when admitted, else ``None``.

    ``runs_in`` records where the sweep will run: ``none`` (a sanity run), ``train_end``, or
    ``infer`` (deferred to ``spectramr infer --test-split``) / ``this_pass`` (that pass)."""
    verdict = sweep_admission_from_run(config, strategy)
    if verdict is None:
        return None
    if not verdict.admitted:
        raise ValueError(f"validation.sampling.sweep refused [{verdict.key}]: {verdict.reason}.")
    sweep = config.validation.sampling.sweep
    facts = sweep_facts_of(strategy)
    deferred = config.data.source.test_pass == "infer"
    runs_in = (
        "none"
        if is_sanity_check
        else "this_pass"
        if validate_only
        else ("infer" if deferred else "train_end")
    )
    return {
        "axis": sweep.axis,
        "values": [float(v) for v in sweep.values],
        "step_consumer": facts.step_consumer,
        "strategy": type(strategy).__name__,
        "runs_in": runs_in,
    }
