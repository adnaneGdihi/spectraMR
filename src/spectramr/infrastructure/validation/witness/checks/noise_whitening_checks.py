"""``noise_prewhitening_is_white``: a declared coil noise covariance must prewhiten to identity (DECLARE, T1).

Applies only to arms that declare ``training.ssdu.noise_covariance`` other than ``white``; any other arm passes
as not applicable. The whitened covariance ``W Psi W^H`` must be within 5% of the identity
(SPEC-LIFECYCLE-001 D5). Cost class: T1, host-side, once per audit, one 4x4 ``eigh``.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.coil_noise_model import (
    CoilNoiseModel,
    noise_covariance_matrix,
)
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["noise_prewhitening_is_white", "whitening_defect"]

_NAME = "noise_prewhitening_is_white"
_CATEGORY = "physics"
_CLASS_IDS = ("physics.noise_prewhitening",)
_KEY = "training.ssdu.noise_covariance"
TOLERANCE = 0.05


def whitening_defect(
    cov: torch.Tensor, whitener: torch.Tensor, tol: float = TOLERANCE
) -> str | None:
    """Message when ``||W Psi W^H - I||_F / sqrt(C)`` exceeds ``tol``, else ``None``."""
    w = whitener.to(torch.complex128)
    eye = torch.eye(w.shape[0], dtype=torch.complex128)
    dev = float(
        torch.linalg.norm(w @ cov.to(torch.complex128) @ w.conj().T - eye) / w.shape[0] ** 0.5
    )
    if dev <= tol:
        return None
    return f"prewhitened covariance deviates {dev:.3f} from identity (limit {tol})."


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=_CLASS_IDS,
    severity=Severity.ERROR,
    description="A declared coil noise covariance prewhitens to within 5% of identity",
    fix_hint="Supply a Hermitian positive-definite covariance whose Psi^-1/2 whitens it.",
)
def noise_prewhitening_is_white(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the declared covariance is not PSD or its whitener leaves it off identity."""
    training = getattr(subject.settings, "training", None)
    ssdu = getattr(training, "ssdu", None)
    source = getattr(ssdu, "noise_covariance", None)
    if source is None or source == "white":
        return _verdict(None, "no coil noise covariance declared; not applicable")
    try:
        cov = noise_covariance_matrix(str(source))
        model = CoilNoiseModel.from_covariance(cov)
    except ValueError as exc:
        return _verdict(str(exc), "")
    return _verdict(
        whitening_defect(model.covariance, model.whitener),
        f"{source} prewhitens to identity within {TOLERANCE:.0%}",
    )


def _verdict(defect: str | None, message: str) -> WitnessVerdict:
    passed = defect is None
    return WitnessVerdict(
        witness_name=_NAME,
        passed=passed,
        message=message if passed else defect,
        severity=Severity.INFO if passed else Severity.ERROR,
        category=_CATEGORY,
        class_ids=_CLASS_IDS,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=() if passed else (_KEY,),
    )
