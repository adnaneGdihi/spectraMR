"""Audit-tier configuration sub-schemas (Idea 7 onwards)."""

from __future__ import annotations

from pydantic import Field

from spectramr.config.schemas.strictness import StrictSchema

from .ksd import KSDAuditConfigSchema


class AuditConfigSchema(StrictSchema):
    """Top-level container for the optional ``audit:`` YAML block.

    Mounts the per-audit sub-schemas (currently only KSD; expandable).
    Declared as a TrainingSettings field so YAMLs that opt into
    ``audit.ksd`` are accepted under ``extra="forbid"``.
    """

    enforce_at_train: bool = Field(
        default=False,
        description=(
            "Refuse `spectramr train` when the strict Tier-0/1 audit rejects this config "
            "(any error, or any warning not waived by name), exactly as "
            "`spectramr audit --strict` does. Off by default while cohorts opt in one "
            "at a time; once every cohort passes, the default flips."
        ),
    )
    ksd: KSDAuditConfigSchema | None = Field(
        default=None,
        description=(
            "Tier-3 kernelised Stein discrepancy defensibility audit "
            "(audit_plan_novel.md Idea 7). Run via "
            "`python -m spectramr.cli audit-ksd <config>`."
        ),
    )


__all__ = ["AuditConfigSchema", "KSDAuditConfigSchema"]
