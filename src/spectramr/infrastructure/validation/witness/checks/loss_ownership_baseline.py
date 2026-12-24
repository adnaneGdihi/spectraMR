"""The strategies whose loss ownership was undeclared when unverified stopped being a pass.

Split out of :mod:`spectramr.infrastructure.validation.witness.checks.loss_ownership_checks`.
"""

from __future__ import annotations

#: Strategies whose arms reached the audit with an undeclared loss ownership when
#: unverified stopped being a pass (2026-11-19). Their unverified verdict is a WARNING;
#: any other strategy's is an ERROR. Shrink-only: a strategy leaves when it declares.
UNDECLARED_OWNERSHIP_BASELINE: frozenset[str] = frozenset(
    {
        "BetaVAEGANStrategy",
        "CUTTrainingStrategy",
        "ConcreteTTOStrategy",
        "ConformalCalibrationStrategy",
        "CrossScannerMRFHarmonisationStrategy",
        "CycleGANTrainingStrategy",
        "DIFFSirenStrategy",
        "DisentangledDiffusionStrategy",
        "DisentangledTrainingStrategy",
        "DisentangledVAETrainingStrategy",
        "EquivariantImagingStrategy",
        "GANTrainingStrategy",
        "GuidedSuperResolutionStrategy",
        "HSSCStrategy",
        "HamiltonianAcquisitionStrategy",
        "HeteroscedasticGANStrategy",
        "MAEPretrainingStrategy",
        "MultiTrainingStrategy",
        "ProgressiveGANStrategy",
        "SE3EquivariantNavigatorStrategy",
        "SliceToVolumeStrategy",
        "VAETrainingStrategy",
        "VQVAETrainingStrategy",
        "ValidationBadgeStrategy",
    }
)
