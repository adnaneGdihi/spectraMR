"""The training objectives a strategy computes on tensors of its own forward.

A strategy lists the ones it needs in ``required_losses`` and an arm declares them under
``losses:``, so the weight and the ``criterion`` of an objective come from the configuration.
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from spectramr.infrastructure.physics.acquisition.mrf_crlb import expected_relative_crlb
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.losses.registry import register_loss
from spectramr.models.losses.standard_losses import mean_squared_gradient


class PairObjective(nn.Module):
    """``criterion`` between what the network predicts and what the strategy asks of it.

    Args:
        criterion: ``l1``, ``l2`` or ``smooth_l1``; the class default when omitted.

    Raises:
        ValueError: any other ``criterion``.
    """

    CRITERIA: ClassVar[tuple[str, ...]] = ("l1", "l2", "smooth_l1")
    DEFAULT_CRITERION: ClassVar[str] = "l2"

    def __init__(self, criterion: str | None = None) -> None:
        super().__init__()
        self.criterion = self.DEFAULT_CRITERION if criterion is None else criterion
        if self.criterion not in self.CRITERIA:
            raise ValueError(
                f"{type(self).__name__}: unknown criterion {criterion!r}; use one of {self.CRITERIA}"
            )

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return shared_loss(self.criterion)(prediction, target)


@register_loss("eps_matching", domain="agnostic", strategy_only=True)
class EpsMatchingLoss(PairObjective):
    """The predicted noise against the noise that was added."""


@register_loss("velocity_matching", domain="agnostic", strategy_only=True)
class VelocityMatchingLoss(PairObjective):
    """The predicted velocity against that of the path between the endpoints."""


@register_loss("consistency_matching", domain="agnostic", strategy_only=True)
class ConsistencyMatchingLoss(PairObjective):
    """The online network at one noise level against its EMA copy at the next lower one."""


@register_loss("embedding_prediction", domain="latent", strategy_only=True)
class EmbeddingPredictionLoss(PairObjective):
    """Predicted embeddings of the hidden blocks against the target encoder's."""

    DEFAULT_CRITERION = "smooth_l1"


@register_loss("cosine_agreement", domain="agnostic", strategy_only=True)
class CosineAgreementLoss(PairObjective):
    """The pairwise cosines of the estimates against those of their inputs."""


@register_loss("bloch_decoding", domain="image", strategy_only=True)
class BlochDecodingLoss(PairObjective):
    """A contrast synthesised from the predicted parameters against the measured one."""

    DEFAULT_CRITERION = "l1"


@register_loss("bloch_identity", domain="image", strategy_only=True)
class BlochIdentityLoss(BlochDecodingLoss):
    """The source contrast synthesised back from the parameters predicted from it."""


@register_loss("bridge_destination", domain="kspace", strategy_only=True)
class BridgeDestinationLoss(PairObjective):
    """The predicted destination k-space against the measured one."""


@register_loss("bridge_residual", domain="kspace", strategy_only=True)
class BridgeResidualLoss(PairObjective):
    """What is left of the corrupted k-space without the prediction against the source's share."""


@register_loss("radial_profile_match", domain="kspace", strategy_only=True)
class RadialProfileMatchLoss(PairObjective):
    """The radially averaged k-space magnitude of the prediction against the measurement's."""


@register_loss("warped_fidelity", domain="image", strategy_only=True)
class WarpedFidelityLoss(PairObjective):
    """The reconstruction moved along the estimated deformation against the target."""

    DEFAULT_CRITERION = "l1"


@register_loss("score_matching", domain="agnostic", strategy_only=True)
class ScoreMatchingLoss(PairObjective):
    """Denoising score matching; ``weight`` is the noise-level weighting of each element."""

    CRITERIA = ("l1", "l2")

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        if weight is None:
            return super().forward(prediction, target)
        if self.criterion == "l2":
            return shared_loss("weighted_mse")(prediction, target, weight)
        return (weight * (prediction - target).abs()).mean()


@register_loss("conditional_score_matching", domain="agnostic", strategy_only=True)
class ConditionalScoreMatchingLoss(ScoreMatchingLoss):
    """:class:`ScoreMatchingLoss` on the score with respect to the conditioning variable."""


@register_loss("measurement_consistency", domain="kspace", strategy_only=True)
class MeasurementConsistencyLoss(nn.Module):
    """``mean(|A x - y| ** 2)`` over complex k-space, the anchor of equivariant imaging."""

    def forward(self, predicted: torch.Tensor, measured: torch.Tensor) -> torch.Tensor:
        residual = predicted - measured
        return (residual.conj() * residual).real.mean()


@register_loss("siren_kspace_fidelity", domain="kspace", strategy_only=True)
class SirenKspaceFidelityLoss(nn.Module):
    """A coordinate network's k-space against the measurement, on the sampled lines if given."""

    def forward(
        self, predicted: torch.Tensor, measured: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if mask is None:
            return shared_loss("l2")(predicted, measured)
        return shared_loss("masked_kspace_l2")(predicted, measured, mask)


@register_loss("relative_crlb", domain="agnostic", strategy_only=True)
class RelativeCRLBLoss(nn.Module):
    """The expected relative Cramer-Rao bound of an MRF pulse train over a (T1, T2) prior."""

    def forward(
        self, pulse: torch.Tensor, t1_ms: torch.Tensor, t2_ms: torch.Tensor, *, te_ms: float
    ) -> torch.Tensor:
        return expected_relative_crlb(pulse, t1_ms, t2_ms, te_ms=te_ms)


@register_loss("cross_view_infonce", domain="latent", strategy_only=True)
class CrossViewInfoNCELoss(nn.Module):
    """InfoNCE between two views: cross-entropy with the positives at ``pos_offset + i``."""

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        temperature: float,
        pos_offset: int = 0,
        same_subject: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``pos_offset`` places the local block in a gathered ``z2``; ``same_subject`` ``[B, N]``
        marks the non-positive columns that are removed from the negatives."""
        logits = F.normalize(z1, dim=-1) @ F.normalize(z2, dim=-1).t() / temperature
        labels = torch.arange(z1.shape[0], device=z1.device) + pos_offset
        if same_subject is not None:
            logits = logits.masked_fill(same_subject, float("-inf"))
        return shared_loss("cross_entropy")(logits, labels)


@register_loss("time_warp_identity", domain="agnostic", strategy_only=True)
class TimeWarpIdentityLoss(nn.Module):
    """Mean squared distance of a time warp ``[..., T]`` from the identity ``0 .. T - 1``."""

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        identity = torch.linspace(0, tau.shape[-1] - 1, tau.shape[-1], device=tau.device)
        return (tau - identity).pow(2).mean()


@register_loss("velocity_smoothness", domain="agnostic", strategy_only=True)
class VelocitySmoothnessLoss(nn.Module):
    """Mean squared spatial gradient of a stationary velocity field."""

    def forward(self, velocity: torch.Tensor) -> torch.Tensor:
        return mean_squared_gradient(velocity)


@register_loss("jacobian_folding", domain="agnostic", strategy_only=True)
class JacobianFoldingLoss(nn.Module):
    """Mean negative part of a deformation's Jacobian determinant."""

    def forward(self, determinant: torch.Tensor) -> torch.Tensor:
        return shared_loss("one_sided_hinge")(-determinant)


@register_loss("girf_ridge", domain="agnostic", strategy_only=True)
class GIRFRidgeLoss(nn.Module):
    """Mean squared distance of a GIRF kernel ``[axes, 1, K]`` from the unit impulse."""

    def forward(self, kernel: torch.Tensor) -> torch.Tensor:
        delta = torch.zeros_like(kernel)
        delta[:, 0, kernel.shape[-1] // 2] = 1.0
        return (kernel - delta).pow(2).mean()
