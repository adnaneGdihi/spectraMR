"""Contrast declarations of the paired and unpaired NIfTI loaders: the per-contrast config, the
filename keyword match, the bidirectional-mode refusal and the unpaired domain pools."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

__all__ = [
    "ContrastConfig",
    "build_unpaired_pools",
    "detect_contrast",
    "refuse_bidirectional_mode",
]

# Valid bidirectional reconstruction-direction modes. NN#3 / pitfall #9: a
# mis-typed value (e.g. 'hf_to_ulf_wrong', 'auto') must raise rather than
# silently invert the input/target direction and corrupt training pairs.
# hf_to_hf / ulf_to_ulf are single-field autoencode modes honored only on the
# nifti_paired path (dataset_instantiator._autoencode_field); the two-file
# ContrastAwarePairedDataset raises NotImplementedError for them.
_VALID_BIDIRECTIONAL_MODES: frozenset[str] = frozenset(
    {"ulf_to_hf", "hf_to_ulf", "hf_to_hf", "ulf_to_ulf"}
)
# The subset that drops one arm and autoencodes the other (input≡target).
_AUTOENCODE_BIDIRECTIONAL_MODES: frozenset[str] = frozenset({"hf_to_hf", "ulf_to_ulf"})


@dataclass
class ContrastConfig:
    """Configuration for a specific MRI contrast.

    Attributes:
        name: Contrast identifier (e.g., 'T1w', 'T2w', '64mT', '3T')
        normalization, percentile, out_range, clamp, noise_gate: Mirrors of the schema's
            ``data.input_contrast`` fields, unread here: the transform chain's
            ``NormalizationPlan`` decides image normalization and ``NoiseGatePlan`` the gate.
        keywords: List of keywords to match in filenames (e.g., ['64mt', 'ulf'])
    """

    name: str
    normalization: Literal["percentile", "zscore", "minmax", "none"] = "percentile"
    percentile: float = 99.5
    out_range: tuple[float, float] = (0.0, 1.0)
    clamp: bool = True
    noise_gate: bool = False
    keywords: list[str] | None = dataclasses.field(default=None)

    def __post_init__(self):
        if self.keywords is None:
            # Default: use name as keyword (lowercase)
            self.keywords = [self.name.lower()]


def detect_contrast(filepath: str, expected: ContrastConfig) -> bool:
    """Detect if file matches expected contrast based on keywords.

    Args:
        filepath: Path to file
        expected: Expected contrast configuration

    Returns:
        True if file matches expected contrast
    """
    filename = Path(filepath).name.lower()
    return any(keyword.lower() in filename for keyword in expected.keywords)


def refuse_bidirectional_mode(bidirectional_mode: str) -> None:
    if bidirectional_mode not in _VALID_BIDIRECTIONAL_MODES:
        raise ValueError(
            f"bidirectional_mode={bidirectional_mode!r} is not recognised. "
            f"Valid values: {sorted(_VALID_BIDIRECTIONAL_MODES)}"
        )
    # Single-field autoencode modes drop one arm; this two-file dataset has
    # no self-supervised branch, so it cannot honor them. Raise (#9/#16)
    # instead of silently falling through to _swap=False (== ulf_to_hf).
    if bidirectional_mode in _AUTOENCODE_BIDIRECTIONAL_MODES:
        raise NotImplementedError(
            f"bidirectional_mode={bidirectional_mode!r} (single-field "
            "autoencode) is implemented only on the nifti_paired path "
            "(dataset_instantiator._autoencode_field); use "
            "dataset_type: nifti_paired."
        )


def build_unpaired_pools(
    index: list[dict], disjoint: bool, exclude: set[str]
) -> tuple[list[dict], list[dict]]:
    def subject(rec: dict) -> str:
        return str(rec.get("subject_id"))

    leaked = sorted({subject(r) for r in index if subject(r) in exclude})
    if leaked:
        raise ValueError(
            f"unpaired training index contains held-out subjects {leaked}; "
            "they must be excluded from both domain pools."
        )
    a_subjects: set[str] | None = None
    b_subjects: set[str] | None = None
    if disjoint:
        # Alternating halves of the sorted subject ids: deterministic and balanced.
        ordered = sorted({subject(r) for r in index})
        a_subjects, b_subjects = set(ordered[0::2]), set(ordered[1::2])
    a_pool = [
        r
        for r in index
        if r.get("primary_path") and (a_subjects is None or subject(r) in a_subjects)
    ]
    b_pool = [
        r
        for r in index
        if r.get("target_path") and (b_subjects is None or subject(r) in b_subjects)
    ]
    if not a_pool or not b_pool:
        raise ValueError(
            "unpaired training needs both domains: got "
            f"{len(a_pool)} domain-A (primary) and {len(b_pool)} domain-B (target) "
            "records in the train split."
        )
    return a_pool, b_pool
