"""``scan_agent.reward``, ``scan_agent.visits`` and ``scan_agent.faults``: what a policy is rewarded for, one
that follows a patient over several visits, and one that knows what is wrong with its scans. All data
is SIMULATED."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_course import ScannerTwinCourseSchema
from spectramr.core.scan_faults import FAULT_NAMES

__all__ = ["ScanFaultsSchema", "ScanRewardSchema", "ScanVisitsSchema", "check_options"]

_FROZEN = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class ScanRewardSchema(BaseModel):
    """Fall of the true map error and of the predicted uncertainty."""

    model_config = _FROZEN

    error_weight: float = Field(1.0, ge=0)
    uncertainty_weight: float = Field(0.25, ge=0)
    lesion_boost: float = Field(9.0, ge=0)
    scale: Literal["total", "per_minute"] = Field(
        "total", description="total: the fall itself, which sums to the final score."
    )
    kspace_weight: float = Field(
        0.0,
        ge=0,
        description="Weight of how much better the new maps explain the k-space had so far than the maps "
        "before the scan did, by the signal formulas; reads no truth. A scan averaged or taken again "
        "earns 0 of it.",
    )
    truth_free: bool = Field(
        False,
        description="The reward alone reads nothing of the simulation's truth: error_weight and "
        "lesion_boost must be 0, and the object is where the first images of a visit show signal. val_loss, "
        "which picks the checkpoint, stays the true map error, and joint trains the mapper on true maps.",
    )
    allow_uncertainty_only: bool = False

    @model_validator(mode="after")
    def refuse_unsure_game(self) -> ScanRewardSchema:
        if self.truth_free and (self.error_weight or self.lesion_boost):
            raise ValueError(
                "scan_agent.reward.truth_free: error_weight and lesion_boost read the true maps, set 0"
            )
        if self.error_weight == 0 and not (self.allow_uncertainty_only or self.kspace_weight):
            raise ValueError(
                "scan_agent.reward.error_weight is 0: a network that grows sure would win without "
                "a better map; weigh kspace_weight, or set allow_uncertainty_only to mean it"
            )
        if not (self.error_weight or self.uncertainty_weight or self.kspace_weight):
            raise ValueError("scan_agent.reward weighs nothing")
        return self


class ScanVisitsSchema(BaseModel):
    """The patient comes back: ``limits`` hold for each visit, which starts with the localiser."""

    model_config = _FROZEN

    count: int = Field(2, ge=2, le=8, description="Visits of a patient.")
    course: ScannerTwinCourseSchema = Field(
        default_factory=ScannerTwinCourseSchema,
        description="How the disease develops. now_days: from its start to the first visit; "
        "interval_days: between two visits; a treatment starts treatment_start_days after the first.",
    )
    change_weight: float = Field(
        1.0,
        ge=0,
        description="Weight in the reward of how well the change since the visit before is known, "
        "with the reward's own error and uncertainty weights.",
    )


class ScanFaultsSchema(BaseModel):
    """Faults of each scan, by the names of ``core.scan_faults``."""

    model_config = _FROZEN

    read: list[str] = Field(
        default_factory=list,
        description="Faults whose strength in each scan the policy is told, as a navigator or a prescan "
        "tells a scanner. With motion, also the size of the path along each axis.",
    )
    estimate: list[str] = Field(
        default_factory=list,
        description="Faults whose estimate by the mapping network (model_kwargs.error_outputs: faults) "
        "is rewarded; state_outputs: faults lets the policy read it.",
    )
    reward_weight: float = Field(
        0.0, ge=0, description="Weight in the reward of the fall of that estimate's error."
    )

    @model_validator(mode="after")
    def validate_names(self) -> ScanFaultsSchema:
        named = [*self.read, *self.estimate]
        if unknown := sorted(set(named) - set(FAULT_NAMES)):
            raise ValueError(f"scan_agent.faults {unknown} are not of {list(FAULT_NAMES)}")
        if not named:
            raise ValueError("scan_agent.faults names no fault: list some under read or estimate")
        if len(set(named)) != len(named):
            raise ValueError("scan_agent.faults names a fault twice: it is read or estimated")
        if bool(self.reward_weight) != bool(self.estimate):
            raise ValueError("scan_agent.faults.estimate and reward_weight go together")
        return self


def check_options(agent: Any) -> None:
    """Refuse what several visits, faults and a reward without truth cannot be combined with."""
    reward, visits, faults = agent.reward, agent.visits, agent.faults
    if faults is not None and faults.read and agent.state != "settings":
        raise ValueError("scan_agent.faults.read goes with the scans had: set state: settings")
    if reward.truth_free and faults is not None and faults.reward_weight:
        raise ValueError(
            "scan_agent.reward.truth_free: faults.reward_weight reads the simulation's faults"
        )
    if visits is not None and reward.scale == "per_minute":
        raise ValueError(
            "scan_agent.visits with reward.scale: per_minute: what a visit leaves unknown of the change "
            "is charged whole while its gains are divided by minutes, so a worse visit would pay: use total"
        )
    if visits is not None and agent.algorithm.name == "contextual_bandit":
        raise ValueError(
            "scan_agent.visits with algorithm: contextual_bandit: it has no return over steps, so the last "
            "scan of a visit alone would pay for what the visit leaves unknown: use reinforce or ppo"
        )
    real = agent.episodes is not None and agent.episodes.real is not None
    if real and (visits is not None or faults is not None or agent.redo):
        raise ValueError(
            "scan_agent.episodes.real: a measured person has one visit, no record of faults and no "
            "scan that can be taken again: leave out visits, faults and redo"
        )
