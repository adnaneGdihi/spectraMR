from collections.abc import Mapping
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    LossTerm,
    Prediction,
    PreparedInputs,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
    NamedTotal,
    own_loss_computer,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.listed_loss_build import pair_term
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers import UnifiedReconstructionLossComputer
from spectramr.models.losses.elementary import shared_loss

# A fixed constant: no config schema field carries it.
CURRICULUM_SWITCH_EPOCH = 10


class DIFFSirenStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """
    Distributed Implicit Fiducial Framework (DIFF) Curriculum Strategy.

    Implements a 2-stage curriculum for SIREN-VarNet architectures:
      - Epochs 1-10: Freeze VarNet. Train only the SIREN Field Interpolator
        using Boundary MSE + PINN Laplacian Loss.
      - Epochs 11+: Unfreeze VarNet. Train End-to-End, receiving gradients
        from image reconstruction (SSIM, HFEN, LNCC) through the Virtual-Coil DC
        blocks down into the SIREN coordinates.
    """

    capabilities = StrategyCapabilities(
        paradigm="diff_siren",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    #: Validation is one ``generator(x)`` forward graded as an image, which this family runs.
    inference_family: ClassVar[str | None] = "reconstruction"

    forwards_loss_components: ClassVar[bool] = True
    objective_needs_input_grad: ClassVar[bool] = True  # Laplacian of S w.r.t. coordinates

    required_losses: ClassVar[Mapping[str, str]] = {
        "lncc": "image_losses",
        "siren_laplacian_energy": "image_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"lncc"})
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = True

    def __init__(self, env=None, device=None, **kwargs):
        """Initialize DIFFSirenStrategy.

        Args:
            env: TrainingEnvironment containing config, models, optimizers.
            device: Optional device override.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(env=env, device=device, **kwargs)

        self.curriculum_switch_epoch = CURRICULUM_SWITCH_EPOCH

        # Models
        self.model = self.env.generator

        # SSOT: Use UnifiedReconstructionLossComputer for reconstruction losses
        self.loss_computer = UnifiedReconstructionLossComputer(
            config=self.config, device=self.device
        )

        # Determine current stage (set in on_epoch_start)
        self.is_stage_2 = False

    def on_epoch_start(self, epoch: int) -> None:
        """Stage 1 trains with the VarNet cascades frozen; stage 2 unfreezes them."""
        super().on_epoch_start(epoch)
        stage_2 = epoch >= self.curriculum_switch_epoch
        if stage_2 and not self.is_stage_2:
            self.logging_service.log_info(f"DIFF-SIREN stage 2 at epoch {epoch}: cascades unfrozen")
        self.is_stage_2 = stage_2
        for param in self.model.cascades.parameters():
            param.requires_grad = stage_2

    def _compute_laplacian_loss(self, siren_model):
        """PINN Laplacian Loss: enforces \\nabla^2 S = 0 on random internal coords."""
        rand_coords = (torch.rand(2000, 2, device=self.device) * 2 - 1).requires_grad_(True)
        S_pred = siren_model(rand_coords)  # [N, 2]

        grad_real = torch.autograd.grad(S_pred[:, 0].sum(), rand_coords, create_graph=True)[0]
        grad_imag = torch.autograd.grad(S_pred[:, 1].sum(), rand_coords, create_graph=True)[0]

        laplace_real_x = torch.autograd.grad(grad_real[:, 0].sum(), rand_coords, create_graph=True)[
            0
        ][:, 0]
        laplace_real_y = torch.autograd.grad(grad_real[:, 1].sum(), rand_coords, create_graph=True)[
            0
        ][:, 1]

        laplace_imag_x = torch.autograd.grad(grad_imag[:, 0].sum(), rand_coords, create_graph=True)[
            0
        ][:, 0]
        laplace_imag_y = torch.autograd.grad(grad_imag[:, 1].sum(), rand_coords, create_graph=True)[
            0
        ][:, 1]

        return shared_loss("siren_laplacian_energy")(
            laplace_real_x + laplace_real_y, laplace_imag_x + laplace_imag_y
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        if step.epoch >= self.curriculum_switch_epoch and not self.is_stage_2:
            self.is_stage_2 = True
        return PreparedInputs(step.input_batch, batch_context={"target": step.target_batch})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        pred = self.model(prepared.model_input)
        return Prediction(pred[0] if isinstance(pred, tuple) else pred)

    def _step_computer(self, terms: tuple[LossTerm, ...]) -> tuple[Any, dict[str, Any]]:
        computer, declared = own_loss_computer(self, terms)
        return NamedTotal(computer, "loss_recon"), declared

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """LNCC and, for a model with a SIREN, its PDE residual, at their declared weights.

        Neither is guarded: a failing term raises rather than collapsing the arm to a plain
        reconstruction (pitfalls #9/#16).
        """
        lncc = pair_term(self, "loss_lncc", "lncc")
        if not hasattr(self.model, "siren"):
            return (lncc,)
        pde = Term(
            "loss_pde",
            lambda ctx: self._compute_laplacian_loss(self.model.siren),
            "siren_laplacian_energy",
        )
        return (lncc, *self._live(pde))
