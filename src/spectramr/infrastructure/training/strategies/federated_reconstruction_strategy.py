"""Federated reconstruction: FedAvg / FedBN rounds over the plain reconstruction loop.

Knobs come from ``training.federated_config`` (:class:`FederatedConfig`); the rounds are
:mod:`.federated_rounds`. No DP and no conformal calibration; the DP variant is
:class:`~.federated_dp_conformal_strategy.FederatedDPConformalULFStrategy`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

from spectramr.domain.exceptions import ConfigurationError

from .mixins.federated_rounds_mixin import FederatedRoundsMixin
from .reconstruction import ReconstructionTrainingStrategy


class FederatedReconstructionStrategy(FederatedRoundsMixin, ReconstructionTrainingStrategy):
    """Reconstruction trained in federated rounds over the declared sites."""

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities,
        paradigm="federated",
        workflows=None,
        lifecycle_stage=None,
    )
    #: The DP variant also runs as a plain DP arm without rounds.
    requires_federated_config: ClassVar[bool] = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        training = getattr(getattr(self, "config", None), "training", None)
        if self.requires_federated_config and getattr(training, "federated_config", None) is None:
            raise ConfigurationError(
                f"{type(self).__name__} needs training.federated_config (num_clients, "
                "aggregation_strategy, num_rounds); without it no federation would run."
            )
