"""Unified MAE Loss Computer for Masked Autoencoder Pretraining.

SSOT Pattern: All loss weighting and initialization centralized.
"""

import logging
from typing import Any

import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses.computers.base import BaseLossComputer, LossOutput
from spectramr.models.losses.weights import (
    LOSS_LISTS,
    canonical_loss_name,
    resolve_loss_weight,
)

#: Terms this computer evaluates itself; every other declared term comes from LossBuilder.
_INLINE_TERMS = frozenset({"l1", "l2"})

logger = logging.getLogger(__name__)


def _masked_mean(error: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Mean of ``error`` over the masked pixels (1 = masked); over every pixel without a mask."""
    if mask is None:
        return error.mean()
    weight = mask.to(error.dtype).expand_as(error)
    return (error * weight).sum() / weight.sum().clamp_min(1.0)


class UnifiedMAELossComputer(BaseLossComputer):
    """Unified loss computer for MAE (Masked Autoencoder) pretraining.

    Implements the MAE reconstruction loss with optional L1 and MSE components.
    Follows SSOT pattern with centralized loss weighting.

    With a ``mask`` every term scores the masked patches only, as in the paper; without one
    (k-space masking, or a network that is fed the masked image) every pixel counts.

    Paper: He et al. "Masked Autoencoders Are Scalable Vision Learners"
    https://arxiv.org/abs/2111.06377
    """

    def __init__(self, config: Any, device: torch.device | str = "cpu"):
        """Initialize Unified MAE Loss Computer.

        Args:
            config: Configuration object with loss weights and settings.
            device: Device to place loss tensors on.
        """
        super().__init__(config, torch.device(device))

    def _initialize_losses(self) -> None:
        """Initialize loss components from config.

        MAE uses:
        - Reconstruction loss (MSE or L1)
        - Optional perceptual loss
        """
        # Element-wise: ``_masked_mean`` reduces them over the masked patches.
        self.mse_loss = torch.nn.MSELoss(reduction="none")
        self.l1_loss = torch.nn.L1Loss(reduction="none")

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        epoch: int = 0,
        iteration: int = 0,
        mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        """Standard compute method required by BaseLossComputer."""
        return self.compute_forward_loss(pred, target, iteration=iteration, mask=mask, **kwargs)

    def compute_forward_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        iteration: int = 0,
        mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        """Compute MAE reconstruction loss (forward pass only, no backward).

        Args:
            pred: Reconstructed image tensor [B, C, H, W]
            target: Target image tensor [B, C, H, W]
            iteration: Current iteration, for scheduled loss weights
            mask: Masked pixels, 1 = masked and scored, broadcastable to ``pred``
            **kwargs: ``losses_dict``, the terms LossBuilder built

        Returns:
            LossOutput with total loss and component dict.
        """
        # Train exactly what the arm declares: weights come from the SSOT table, and a
        # term it does not declare contributes nothing (#2280).
        table = self._weight_table
        if table.get("l2") is None and table.get("l1") is None:
            # An empty objective would back-propagate zeros and report success (#177).
            raise ConfigurationError(
                "UnifiedMAELossComputer: the arm declares neither an mse nor an l1 term, "
                "so there is no reconstruction objective. Declare one under "
                "losses.image_losses."
            )
        scheduled = self.scheduled_weights
        mse_weight = resolve_loss_weight(
            table, "l2", scheduled=scheduled, iteration=iteration, declared_only=True
        )
        l1_weight = resolve_loss_weight(
            table, "l1", scheduled=scheduled, iteration=iteration, declared_only=True
        )

        mse_loss = _masked_mean(self.mse_loss(pred, target), mask)
        l1_loss = _masked_mean(self.l1_loss(pred, target), mask)

        weighted_mse = mse_loss * mse_weight
        weighted_l1 = l1_loss * l1_weight
        total_loss = weighted_mse + weighted_l1

        components = {"reconstruction_loss": weighted_mse}
        if l1_weight > 0:
            components["l1_loss"] = weighted_l1

        # A built term takes images, so its visible patches are the target's: no error, no gradient.
        scored = pred if mask is None else torch.where(mask.bool(), pred, target)
        for name, loss_fn in self._builder_terms(kwargs.get("losses_dict")):
            value = loss_fn(scored, target)
            if not isinstance(value, torch.Tensor):
                raise ConfigurationError(
                    f"UnifiedMAELossComputer: loss {name!r} returned "
                    f"{type(value).__name__}, not a scalar tensor."
                )
            term = value * self._get_loss_weight(name, iteration=iteration)
            components[f"loss_{name}"] = term
            total_loss = total_loss + term

        # Detached tensors, not ``float()``: two device syncs per step for a dict
        # no training-path caller reads.
        return LossOutput(
            total=total_loss,
            components=components,
            metrics={
                "reconstruction": mse_loss.detach(),
                "l1": l1_loss.detach(),
            },
        )

    def _builder_terms(self, losses_dict: dict[str, Any] | None) -> list[tuple[str, Any]]:
        """The declared terms other than l1/l2, as LossBuilder built them (``env.losses``).

        A declared entry the builder output lacks raises: dropping it would train an
        objective the arm did not declare (#1918).
        """
        built = losses_dict or {}
        declared = getattr(self, "_declared_builder_terms", None)
        if declared is None:
            losses_cfg = getattr(self.config, "losses", None)
            declared = self._declared_builder_terms = frozenset(
                entry.name
                for list_name in LOSS_LISTS
                for entry in (getattr(losses_cfg, list_name, None) or [])
                if entry.enabled
                and entry.weight > 0
                and canonical_loss_name(entry.name) not in _INLINE_TERMS
            )
        missing = sorted(declared - set(built))
        if missing:
            raise ConfigurationError(
                f"UnifiedMAELossComputer: declared loss(es) {missing} were not handed over "
                "as built by LossBuilder (losses_dict), so they would not be trained."
            )
        return [(name, built[name]) for name in sorted(declared)]


__all__ = ["UnifiedMAELossComputer"]
