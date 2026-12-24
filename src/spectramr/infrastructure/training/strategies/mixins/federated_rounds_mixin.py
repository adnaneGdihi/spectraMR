"""Routes a strategy's steps through FedAvg / FedBN rounds (``training.federated_config``).

Inactive unless the arm declares ``training.federated_config``. Then each training batch
names its client, :class:`~..federated_rounds.FederatedRoundController` swaps the model
at block boundaries, and validation scores each site with its own model and reports
``<metric>/site_<name>``. A host that adds DP overrides ``_on_federated_built`` and
``_on_federated_client`` to keep one accountant per site.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.domain.exceptions import ConfigurationError

from ..federated_rounds import FederatedRoundController, build_round_controller

__all__ = ["FederatedRoundsMixin"]


class FederatedRoundsMixin:
    """Federated rounds over a DP reconstruction strategy."""

    #: train_step delegates to super().train_step on its only return path.
    applies_pre_loss_target: ClassVar[bool] = True
    delegates_to_base_train_step: ClassVar[bool] = True

    _fed: FederatedRoundController | None = None

    def _federated(self) -> FederatedRoundController | None:
        """The round controller, built on first use (it needs the optimizer and loaders)."""
        training = getattr(self.config, "training", None)
        if getattr(training, "federated_config", None) is None:
            return None
        if self._fed is None:
            loaders = self.env.data_loaders
            train = loaders["train"]
            self._fed = build_round_controller(
                self.config, self.env.generator, self.env.opt_g, train
            )
            self._on_federated_built(train.client_sizes())
            val = loaders.get("val")
            if not hasattr(val, "on_site"):
                raise ConfigurationError("federated validation needs the per-site val loader")
            val.on_site = self._fed.use_site
        return self._fed

    def _on_federated_built(self, client_sizes: dict[str, int]) -> None:
        """Hook: a host adding per-site state builds it here."""

    def _on_federated_client(self, client: str) -> None:
        """Hook: called before each training step with that batch's client."""

    def train_step(
        self,
        batch: Any,
        epoch: int,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        fed = self._federated()
        if fed is not None:
            client = read_batch_field(batch, "federated_client")
            if client is None:
                raise RuntimeError("federated round: the batch carries no federated_client tag")
            fed.before_step(client, bool(read_batch_field(batch, "federated_block_end")))
            self._on_federated_client(client)
        return super().train_step(batch, epoch, input_batch, target_batch, **kwargs)

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        metrics = super().validation_step(
            input_batch, target_batch, batch_data=batch_data, **kwargs
        )
        site = self._fed.val_site if self._fed is not None else None
        if site is None:
            return metrics
        # Per-site columns beside the pooled ones; the loop weighs each key by its own samples.
        return {**metrics, **{f"{k}/site_{site}": v for k, v in metrics.items()}}

    def on_validation_start(self) -> None:
        super().on_validation_start()
        fed = self._federated()
        if fed is not None:
            fed.begin_validation()

    def on_validation_end(self, metrics: dict[str, float]) -> None:
        if self._fed is not None:
            self._fed.end_validation()
        super().on_validation_end(metrics)

    def check_strategy_state(self, state: dict[str, Any] | None) -> None:
        if getattr(self.config.training, "federated_config", None) is not None:
            raise RuntimeError(
                "federated: resuming a federated run is not supported; the "
                "per-site accountants and the round position are not checkpointed"
            )
        super().check_strategy_state(state)
