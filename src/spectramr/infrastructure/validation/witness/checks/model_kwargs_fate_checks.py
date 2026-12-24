"""The acceptance of every ``model.model_kwargs`` key, reported at the severity the judge gives it.

``model_kwargs`` is constructor-only (Article 8.3): a key is accepted iff the constructor's
schema declares it, after relocation. :func:`judge_model_kwargs` owns the answer,
:func:`settings_kwarg_refusals` the constructor's own refusals and
:func:`misplaced_model_kwargs` the keys another owner takes or the constructor does not
declare (step 2b). Both are ERRORs: the build raises on them, so the arm dies seconds into
the run (#2047). A key a ``**kwargs`` constructor takes without naming it is accepted
unverified, and a ``physics.data_consistency`` knob the resolved ``dc_method`` cannot read
is inert. Both stay at INFO, because a WARNING exits 2 under ``audit --strict``.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["model_kwargs_reach_the_constructor"]

_CATEGORY = "model_kwargs"
_NAME = "model_kwargs_reach_the_constructor"
_FIX_HINT = (
    "Rename the key to a parameter the constructor names, move it to the block that "
    "owns it, or delete it."
)
_REFUSED_HINT = (
    "Change model.model_kwargs so backbone_type can consume every key, as each message "
    "says; the generator raises on the same rules at construction."
)
_MISPLACED_HINT = (
    "Move each key to the path its message names, delete the SSOT copy, or delete a key "
    "the constructor does not declare."
)
_DC_HINT = (
    "Delete the key, or choose a dc_method whose layer reads it: hard DC replaces the "
    "acquired bins rather than blending toward them, so it takes no weight."
)


def _verdict(
    passed: bool,
    message: str,
    keys: tuple[str, ...] = (),
    severity: Severity = Severity.INFO,
    hint: str = _FIX_HINT,
) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=_NAME,
        passed=passed,
        message=message,
        severity=severity,
        category=_CATEGORY,
        stage=Stage.CONSTRUCT,
        tier=Tier.T1,
        yaml_keys=keys,
        fix_hint=None if passed else hint,
    )


def _yaml_keys(keys: Any) -> tuple[str, ...]:
    return tuple(f"model.model_kwargs.{k}" for k in sorted(keys))


def _dc_knob_verdicts(settings: Any) -> list[WitnessVerdict]:
    """One INFO verdict naming the declared DC knobs the resolved ``dc_method`` cannot read.

    Only for a class that declares a closed ``kwargs_params``: the fate table is derived
    from the generator's DC dispatch, and the legacy check reports every other class.
    """
    from spectramr.infrastructure.builders.model_kwarg_claims import settings_states_readership
    from spectramr.infrastructure.physics.dc_settings import (
        DC_SSOT_KEYS,
        dc_inert_reason,
        declared_dc_knobs,
    )

    if not settings_states_readership(settings):
        return []
    inert = {
        knob: dc_inert_reason(method, knob)
        for knob, _value, method, read in declared_dc_knobs(settings)
        if not read
    }
    if not inert:
        return []
    detail = ", ".join(f"{k} (inert: {why})" for k, why in inert.items())
    message = f"{len(inert)} physics.data_consistency knob(s) unread by the DC layer: {detail}"
    keys = tuple(f"physics.data_consistency.{dict(DC_SSOT_KEYS)[k]}" for k in inert)
    return [_verdict(False, message, keys, hint=_DC_HINT)]


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.CONSTRUCT,
    tiers=(Tier.T0, Tier.T1),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="Every model.model_kwargs key reaches the generator constructor",
    fix_hint=_FIX_HINT,
)
def model_kwargs_reach_the_constructor(subject: WitnessSubject) -> list[WitnessVerdict]:
    """ERROR on a refusal or a misplaced key; INFO for a key a ``**kwargs`` constructor swallows."""
    from spectramr.infrastructure.builders.kwarg_fate import settings_kwarg_refusals
    from spectramr.infrastructure.builders.model_kwarg_relocations import (
        KwargClass,
        judge_model_kwargs,
    )

    settings = subject.settings
    verdicts: list[WitnessVerdict] = []
    refusals = settings_kwarg_refusals(settings)
    if refusals:
        keys = _yaml_keys({k for r in refusals for k in r.keys})
        message = " | ".join(r.message for r in refusals)
        verdicts.append(_verdict(False, message, keys, Severity.ERROR, _REFUSED_HINT))
    verdicts.extend(_dc_knob_verdicts(settings))
    try:
        judged = judge_model_kwargs(settings)
    except Exception as exc:  # the build reports its own refusal; the census stays advisory
        message = f"UNVERIFIED: judgement not computed ({type(exc).__name__}: {exc})"
        return verdicts or [_verdict(True, message)]
    misplaced = {k: j.message for k, j in judged.items() if j.misplaced}
    if misplaced:
        message = " | ".join(misplaced.values())
        keys = _yaml_keys(misplaced)
        verdicts.append(_verdict(False, message, keys, Severity.ERROR, _MISPLACED_HINT))
    swallowed = {k: j for k, j in judged.items() if j.kind is KwargClass.SWALLOWED}
    if swallowed:
        detail = ", ".join(f"{k} ({j.fate.reason or j.owner})" for k, j in sorted(swallowed.items()))
        message = (
            f"{len(swallowed)} of {len(judged)} model.model_kwargs key(s) taken by **kwargs "
            f"without being named: {detail}"
        )
        verdicts.append(_verdict(False, message, _yaml_keys(swallowed)))
    if not verdicts:
        verdicts.append(_verdict(True, f"every model.model_kwargs key of {len(judged)} is accepted"))
    return verdicts
