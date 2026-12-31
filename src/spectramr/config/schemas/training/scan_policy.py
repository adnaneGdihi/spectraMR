"""``training.multi_parameter.scan_policy``: which scan a patient gets next, under a time budget."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["ScanPolicySchema"]


class ScanPolicySchema(BaseModel):
    """Validation acquires each session contrast by contrast under every listed policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policies: list[str] = Field(
        min_length=1, description="Registered protocol policies, compared at the same budget."
    )
    budget_s: float = Field(gt=0, description="Scan time each patient gets, in seconds.")
    order: list[int] | None = Field(
        default=None, description="Contrast indices the 'fixed' policy acquires, in turn."
    )
