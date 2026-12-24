"""Training configuration schemas.

The live ``training:`` block is :class:`~spectramr.config.schemas.training.base.TrainingStrategyConfigSchema`;
this package holds it and the per-paradigm sub-block schemas it mounts. Import those from their
modules; the names re-exported here are the ones consumed outside the package.
"""

from __future__ import annotations

from .acq_hypernetwork import AcqHypernetworkConfig
from .dispersion_bloch_ae import DispersionBlochAEConfig
from .mcgi import MCGIConfig
from .operator_id import OperatorIDConfig

__all__ = [
    "AcqHypernetworkConfig",
    "DispersionBlochAEConfig",
    "MCGIConfig",
    "OperatorIDConfig",
]
