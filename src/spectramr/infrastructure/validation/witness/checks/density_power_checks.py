"""An arm whose k-space mask process runs on an undeclared ``density_power`` (2026-11-20).

``resolve_undersampling_kwargs`` applies 1.6 to a block that leaves
``density_power`` unset, while the schema default and the dumped config say 2.0. The
owner decision is that the arm declares the value it runs. The resolver keeps
applying 1.6 with a warning, so trained runs whose declared block predates the
decision still rebuild for predict and resume, and the ``active/`` and ``training/``
arms that do not declare it still build; this witness is the refusal. The message
has one owner, :func:`undeclared_density_power`. A family that does not read
``density_power`` needs no declaration, and declaring one there is refused as an inert knob
by ``undersampling_density_power_is_read`` (owner :func:`inert_density_power`).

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

__all__ = [
    "density_power_defects",
    "inert_density_power_defects",
    "undersampling_density_power_declared",
    "undersampling_density_power_is_read",
]

_CATEGORY = "silent_fallback"
_NAME = "undersampling_density_power_declared"
_FIX_HINT = "Declare density_power in the named undersampling block; 1.6 is what it has run."


def density_power_defects(settings: Any) -> dict[str, str]:
    """``{block path: message}`` for each mask-process block leaving ``density_power`` unset."""
    from spectramr.infrastructure.validation.mask_process_surfaces import mask_process_surfaces
    from spectramr.models.diffusion.kspace_process import undeclared_density_power

    defects = {}
    for path, block, overrides in mask_process_surfaces(settings):
        message = undeclared_density_power(block, overrides, block_path=path)
        if message is not None:
            defects[path] = message
    return defects


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T0, Tier.T1),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="Every undersampling block a mask process is built from declares density_power",
    fix_hint=_FIX_HINT,
)
def undersampling_density_power_declared(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the resolver would apply its undeclared ``density_power``."""
    defects = density_power_defects(subject.settings)
    if not defects:
        return WitnessVerdict(
            witness_name=_NAME,
            passed=True,
            message="density_power is declared wherever a mask process is resolved",
            severity=Severity.INFO,
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T0,
        )
    return WitnessVerdict(
        witness_name=_NAME,
        passed=False,
        message=" | ".join(defects.values()),
        severity=Severity.ERROR,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T0,
        yaml_keys=tuple(f"{path}.density_power" for path in defects),
        fix_hint=_FIX_HINT,
    )


_INERT_NAME = "undersampling_density_power_is_read"
_INERT_CATEGORY = "advertised_but_inert"
_INERT_FIX_HINT = "Remove density_power from the named block; its mask family never reads it."


def inert_density_power_defects(settings: Any) -> dict[str, str]:
    """``{block path: message}`` for each mask-process block declaring an unread density_power."""
    from spectramr.infrastructure.validation.mask_process_surfaces import mask_process_surfaces
    from spectramr.models.diffusion.kspace_process import inert_density_power

    defects = {}
    for path, block, overrides in mask_process_surfaces(settings):
        message = inert_density_power(block, overrides, block_path=path)
        if message is not None:
            defects[path] = message
    return defects


@register_witness(
    _INERT_NAME,
    category=_INERT_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T0, Tier.T1),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="density_power is declared only where the mask family reads it",
    fix_hint=_INERT_FIX_HINT,
)
def undersampling_density_power_is_read(subject: WitnessSubject) -> WitnessVerdict:
    """Error when a block declares ``density_power`` on a family that does not read it."""
    defects = inert_density_power_defects(subject.settings)
    if not defects:
        return WitnessVerdict(
            witness_name=_INERT_NAME,
            passed=True,
            message="every declared density_power reaches a family that reads it",
            severity=Severity.INFO,
            category=_INERT_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T0,
        )
    return WitnessVerdict(
        witness_name=_INERT_NAME,
        passed=False,
        message=" | ".join(defects.values()),
        severity=Severity.ERROR,
        category=_INERT_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T0,
        yaml_keys=tuple(f"{path}.density_power" for path in defects),
        fix_hint=_INERT_FIX_HINT,
    )
