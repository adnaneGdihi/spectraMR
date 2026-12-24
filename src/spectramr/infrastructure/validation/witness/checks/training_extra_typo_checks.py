"""A ``training.*`` extra that is a near-miss of a declared ``training`` field.

``training`` is ``TrainingStrategyConfigSchema`` with ``extra="allow"``, so a
misspelt key (``training.determinstic``, ``training.enable_cudn``) parses, lands
in ``model_extra`` and is read by nothing, while the declared field it meant
keeps its default. The execution ledger records every such extra as
``EXTRA_ALLOW_UNTYPED`` but never surfaces it.

The rule is the narrow, exact one: an extra of at least :data:`MIN_KEY_LENGTH`
characters within edit distance :data:`MAX_DISTANCE` of a declared field (or
alias) of the same block, whose length therefore differs from that field's by at
most :data:`MAX_DISTANCE` as well. Whether an extra is *read* is not decided
here: the repo has no reliable signal for that (``config.key_reachability``
reports ``NO_READ_FOUND`` as absence of evidence, and strategies consume extras
through ``model_dump``/``getattr``).

Without the length floor the corpus hit 6 files, all legitimate three-letter
extras (``ssl``~``ssdu``, ``mmd``~``mae``, ``tta``~``tto``/``ttt``); with it, none.
"""

from __future__ import annotations

from functools import cache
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

__all__ = [
    "MAX_DISTANCE",
    "MIN_KEY_LENGTH",
    "REGISTRATION",
    "declared_training_keys",
    "edit_distance",
    "misspelt_training_extras",
    "training_extras_near_declared",
]

_CATEGORY = "dead_knob"
_NAME = "training_extras_near_declared"
MAX_DISTANCE = 2
# Short names are within two edits of many unrelated short names.
MIN_KEY_LENGTH = 5
_FIX_HINT = "Correct the spelling to the declared field, or rename the extra away from it."
REGISTRATION: dict[str, Any] = {
    "category": _CATEGORY,
    "stage": Stage.DECLARE,
    "tiers": (Tier.T0, Tier.T1),
    "subjects": (Subject.CONFIG,),
    "severity": Severity.WARNING,
    "description": "No training.* extra is a near-miss spelling of a declared training field",
    "fix_hint": _FIX_HINT,
}


def edit_distance(a: str, b: str, cap: int = MAX_DISTANCE) -> int:
    """Levenshtein distance, returning ``cap + 1`` as soon as it must exceed ``cap``."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return min(prev[-1], cap + 1)


@cache
def declared_training_keys() -> frozenset[str]:
    """Every spelling the live ``training`` block accepts as a field: names and aliases."""
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

    keys: set[str] = set()
    for name, info in TrainingStrategyConfigSchema.model_fields.items():
        keys.add(name)
        for attr in ("alias", "validation_alias"):
            value = getattr(info, attr, None)
            if isinstance(value, str):
                keys.add(value)
            elif value is not None:
                keys.update(c for c in getattr(value, "choices", ()) if isinstance(c, str))
    return frozenset(keys)


def misspelt_training_extras(raw: dict | None) -> dict[str, tuple[str, ...]]:
    """``{extra: (declared fields it is a near-miss of, ...)}``; empty when there is none."""
    training = (raw or {}).get("training")
    if not isinstance(training, dict):
        return {}
    declared = declared_training_keys()
    found: dict[str, tuple[str, ...]] = {}
    extras = (
        k for k in training if isinstance(k, str) and len(k) >= MIN_KEY_LENGTH and k not in declared
    )
    for key in sorted(extras):
        near = tuple(sorted(f for f in declared if edit_distance(key, f) <= MAX_DISTANCE))
        if near:
            found[key] = near
    return found


@register_witness(_NAME, **REGISTRATION)
def training_extras_near_declared(subject: WitnessSubject) -> WitnessVerdict:
    """Warn on each ``training.*`` extra within edit distance 2 of a declared field."""
    found = misspelt_training_extras(subject.raw_config)
    if not found:
        return WitnessVerdict(
            witness_name=_NAME,
            passed=True,
            message="no training.* extra is a near-miss of a declared field",
            severity=Severity.INFO,
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T0,
        )
    listed = "; ".join(
        f"training.{key} (did you mean {' / '.join(f'training.{n}' for n in near)}?)"
        for key, near in found.items()
    )
    return WitnessVerdict(
        witness_name=_NAME,
        passed=False,
        message=(
            f"{listed}: an undeclared training key is carried as an untyped extra and read "
            "by nothing, while the declared field keeps its default."
        ),
        severity=Severity.WARNING,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T0,
        yaml_keys=tuple(f"training.{key}" for key in found),
        fix_hint=_FIX_HINT,
    )
