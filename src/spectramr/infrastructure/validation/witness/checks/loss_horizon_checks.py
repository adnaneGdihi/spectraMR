"""``ring_rung_normalized_l1``'s ``num_rungs`` equals the arm's ladder length T (loss v4, P1.3).

The loss holds one normaliser row per rung and asserts every drawn timestep lies in
``[0, num_rungs)``. A shorter ladder fires that assert only once the curriculum opens the
top rung, hours into the run; a longer one leaves rows that never train. The ladder
length is read from both places an arm declares it: ``training.diffusion.timesteps``,
which bounds the timesteps the diffusion strategy draws, and ``model.model_kwargs``
(``model_kwargs_horizon``), which sizes the generator's time embedding.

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
from spectramr.models.generators.kspace_horizon_stamp import model_kwargs_horizon

__all__ = ["LOSS_NAME", "ring_rung_horizon_defect", "ring_rung_loss_matches_horizon"]

_CATEGORY = "loss_horizon"
_NAME = "ring_rung_loss_matches_horizon"
LOSS_NAME = "ring_rung_normalized_l1"
_LISTS = ("kspace_losses", "image_losses", "complex_losses", "latent_losses")


def _declared_entries(losses: dict[str, Any]) -> list[dict[str, Any]]:
    entries = [e for key in _LISTS for e in (losses.get(key) or []) if isinstance(e, dict)]
    return [e for e in entries if e.get("name") == LOSS_NAME and e.get("enabled", True)]


def ring_rung_horizon_defect(raw: dict[str, Any] | None) -> str | None:
    """The finding, or None: an enabled entry whose ``num_rungs`` is not the arm's T."""
    raw = raw or {}
    entries = _declared_entries(raw.get("losses") or {})
    if not entries:
        return None
    model_kwargs = (raw.get("model") or {}).get("model_kwargs") or {}
    diffusion = (raw.get("training") or {}).get("diffusion") or {}
    horizons = {
        "model.model_kwargs": model_kwargs_horizon(model_kwargs),
        "training.diffusion.timesteps": diffusion.get("timesteps"),
    }
    declared = {key: int(value) for key, value in horizons.items() if value is not None}
    if not declared:
        return (
            f"{LOSS_NAME} is listed but the arm declares no ladder length (neither "
            "training.diffusion.timesteps nor model.model_kwargs.timesteps)."
        )
    for entry in entries:
        num_rungs = (entry.get("kwargs") or {}).get("num_rungs")
        mismatched = {key: value for key, value in declared.items() if value != num_rungs}
        if mismatched:
            return (
                f"{LOSS_NAME} declares num_rungs={num_rungs!r}, but the arm's ladder is "
                f"{mismatched}; the normaliser needs one row per rung."
            )
    return None


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T0, Tier.T1),
    subjects=(Subject.CONFIG,),
    # The failure-class taxonomy is not published in-tree (nex_reference_checks.py),
    # so no id is claimed rather than an invented one.
    severity=Severity.ERROR,
    description=f"{LOSS_NAME}.kwargs.num_rungs equals the arm's ladder length T",
    fix_hint=f"Set {LOSS_NAME} kwargs.num_rungs to training.diffusion.timesteps.",
)
def ring_rung_loss_matches_horizon(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the normaliser's rung count disagrees with the ladder."""
    message = ring_rung_horizon_defect(subject.raw_config)
    if message is None:
        return WitnessVerdict(
            witness_name=_NAME,
            passed=True,
            message=f"{LOSS_NAME} absent or sized to the ladder",
            severity=Severity.INFO,
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T0,
        )
    return WitnessVerdict(
        witness_name=_NAME,
        passed=False,
        message=message,
        severity=Severity.ERROR,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T0,
        yaml_keys=(
            "losses.kspace_losses",
            "training.diffusion.timesteps",
            "model.model_kwargs.timesteps",
        ),
        fix_hint=f"Set {LOSS_NAME} kwargs.num_rungs to training.diffusion.timesteps.",
    )
