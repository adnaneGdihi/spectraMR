"""One axis of a sample's group tuple (SPEC-LIFECYCLE-001 D12), dependency-free."""

from enum import StrEnum

__all__ = ["GroupAxis"]


class GroupAxis(StrEnum):
    """One axis of a sample's group tuple (SPEC-LIFECYCLE-001 D12).

    The values are the spellings ``ShiftAxis`` (H7) reuses where the two overlap.
    """

    FIELD = "field"
    VENDOR = "vendor"
    SITE = "site"
    CONTRAST = "contrast"
    PATHOLOGY = "pathology"
    ANATOMY = "anatomy"
