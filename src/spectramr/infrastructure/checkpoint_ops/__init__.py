"""Checkpoint operations (SPEC-LIFECYCLE-001 X3): importing the package registers the built-in ones."""

from spectramr.infrastructure.checkpoint_ops import (  # noqa: F401
    compress,
    dice_risk,
    ema_select,
    equivariance_conformal,
    fisher_diagonal,
    fit_ood_gate,
    mode_connectivity,
    pac_bayes,
    pathology_recall,
    phys_residual_conformal,
    r1_conformal,
    r2_chd,
    registry,
    soup,
    swa,
)
