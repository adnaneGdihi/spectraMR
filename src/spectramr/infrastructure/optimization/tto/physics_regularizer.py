"""Physics regularization for Test-Time Optimization."""

import logging

import torch

from spectramr.infrastructure.optimization.regularizers.knn_graph import KNNGraphRegularizer

from .parameter_extractor import OptimizableParameters

logger = logging.getLogger(__name__)

# The one owner of the opacity-sparsity default; the optimizer and the pipeline import it.
DEFAULT_LAMBDA_SPARSITY = 0.01


class PhysicsRegularizer:
    """Applies physics-based regularization and constraints during TTO.

    Supports opacity sparsity and KNN local consistency. Bloch and divergence terms
    live in ``tto.objectives`` and ``physics.leray_projection``.
    """

    def __init__(
        self,
        lambda_sparsity: float = DEFAULT_LAMBDA_SPARSITY,
        lambda_knn: float = 0.0,
        knn_k: int = 5,
        device: torch.device = torch.device("cpu"),
    ):
        """
        Args:
            lambda_sparsity: Weight for opacity sparsity loss. 0 disables.
            lambda_knn: Weight for KNN graph regularization. 0 disables.
            knn_k: Number of neighbors for KNN graph. Ignored if lambda_knn=0.
            device: Computation device.
        """
        self.lambda_sparsity = lambda_sparsity
        self.lambda_knn = lambda_knn
        self.device = device

        # Initialize optional regularizers
        self.knn_regularizer = KNNGraphRegularizer(k=knn_k).to(device) if lambda_knn > 0 else None

    def compute_regularization_loss(
        self,
        params: OptimizableParameters,
        means_eval: torch.Tensor,
        kspace_pred: torch.Tensor,
        k_coords: torch.Tensor,
        dc_loss: torch.Tensor,
        step: int = 0,
    ) -> tuple[torch.Tensor, dict]:
        """Compute total regularization loss from all enabled constraints.

        Args:
            params: Optimizable parameters (for opacity and features).
            means_eval: Evaluated means (N, 3) for spatial reference.
            kspace_pred: Predicted k-space for divergence-free term.
            k_coords: K-space coordinates for divergence-free term.
            dc_loss: Data consistency loss (for logging relative magnitudes).
            step: Current optimization step (for logging).

        Returns:
            tuple: (total_regularization_loss, loss_dict)
                where loss_dict contains individual loss components for monitoring.
        """
        total_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        loss_dict = {}

        # 1. Sparsity loss: L1 on the activated opacity (sigmoid of the optimised logit)
        if self.lambda_sparsity > 0 and params.opacity is not None:
            sparsity_loss = torch.mean(params.opacity)
            total_loss = total_loss + self.lambda_sparsity * sparsity_loss
            loss_dict["sparsity"] = sparsity_loss.detach()

        # 2. KNN graph regularization: smooth feature variation locally
        if self.knn_regularizer is not None and params.features is not None:
            knn_loss = self.knn_regularizer(positions=means_eval, attributes=params.features)
            if isinstance(knn_loss, torch.Tensor):
                weighted_loss = self.lambda_knn * knn_loss
                total_loss = total_loss + weighted_loss
                loss_dict["knn"] = knn_loss.item()
            else:
                loss_dict["knn"] = float(knn_loss)

        # Log at first step
        if step == 0 and any(self.lambda_sparsity > 0 for _ in [1]):  # Log weights
            logger.info(
                f"TTO regularization weights: "
                f"sparsity={self.lambda_sparsity}, knn={self.lambda_knn}"
            )

        return total_loss, loss_dict

    def post_step_constraints(self, params: OptimizableParameters) -> None:
        """Hard constraints after each step: none left, opacity stays in (0, 1) via its sigmoid."""
