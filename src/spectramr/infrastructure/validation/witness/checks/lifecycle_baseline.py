"""The strategy classes that declared no ``lifecycle_stage`` when the lifecycle ratchet landed.

Split out of :mod:`spectramr.infrastructure.validation.witness.checks.lifecycle_checks`, which
reads it at audit time (so it lives in ``src``, not under ``tests/``).
"""

from __future__ import annotations

#: Dotted ``module.Class`` of every strategy with ``StrategyCapabilities.lifecycle_stage is None``.
#: Shrink-only: annotate a class and delete its line here; a stale or missing line fails
#: ``tests/architecture/test_lifecycle_stage_ratchet.py``.
UNANNOTATED_STRATEGY_BASELINE: frozenset[str] = frozenset(
    {
        "spectramr.infrastructure.training.strategies.bloch_manifold_dps_strategy.BlochManifoldDPSStrategy",
        "spectramr.infrastructure.training.strategies.calibrated_qmap_strategy.CalibratedQMapStrategy",
        "spectramr.infrastructure.training.strategies.conformal_calibration_strategy.ValidationBadgeStrategy",
        "spectramr.infrastructure.training.strategies.federated_dp_conformal_strategy.FederatedDPConformalULFStrategy",
        "spectramr.infrastructure.training.strategies.federated_reconstruction_strategy.FederatedReconstructionStrategy",
        "spectramr.infrastructure.training.strategies.hardware_warp_calibration_strategy.HardwareWarpCalibrationStrategy",
        "spectramr.infrastructure.training.strategies.physics_equivariant_ssl_strategy.PhysicsEquivariantSSLStrategy",
        "spectramr.infrastructure.training.strategies.pmps_strategies.CorruptionCalibrationStrategy",
        "spectramr.infrastructure.training.strategies.pmps_strategies.DataEfficiencyHarnessStrategy",
        "spectramr.infrastructure.training.strategies.pmps_strategies.PairedSynthesisStrategy",
        "spectramr.infrastructure.training.strategies.quality_matching_strategy.QualityMatchingStrategy",
        "spectramr.infrastructure.training.strategies.ulf_redegrad_tta_strategy.UlfReDegradationTTAStrategy",
    }
)
