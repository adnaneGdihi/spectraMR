"""K-space SFC/conformal strategies — §§1 and 2 of the SFC plan.

Two minimal training strategies sharing this module:

* :class:`AdaptiveSFCHSSCStrategy` (``adaptive_sfc_hssc``) — content-
  adaptive quasi-conformal SFC over k-space for state-space
  reconstruction. Strictly generalises HSSC: when the learned
  Beltrami coefficient is zero the strategy degenerates to a fixed
  Hilbert traversal.
* :class:`ConformalDiffusionReconStrategy`
  (``conformal_diffusion_recon``) — diffusion reconstruction in
  conformally-mapped k-space coordinates with the
  :class:`ConformalDataConsistency` projection used as a hard DC
  step every reverse iteration.

Both strategies are minimal in lines: they reuse the framework's
losses (L1, MSE) and only add the SFC-/conformal-specific terms via
the registered losses in :mod:`spectramr.models.losses.conformal_geometry`.

References (numbers match the plan):
    [1] Ahlfors, *Lectures on Quasiconformal Mappings*, AMS, 2006.
    [3] Ahlfors, *Complex Analysis*, McGraw-Hill, 1979.
    [4] Driscoll & Trefethen, *Schwarz-Christoffel Mapping*, CUP, 2002.
    [8] Lui et al., "Teichmüller mapping", *SIAM J. Imag. Sci.*, 2014.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.distributed.owned_modules import OWNED_MODULE
from spectramr.infrastructure.physics.data_consistency import ConformalDataConsistency
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.mixins.utils import (
    _callable_accepts_kwarg,
)
from spectramr.infrastructure.training.strategies.sfc_conformal_losses import (
    _inline_weight,
    conformal_dc,
    noised_target,
)
from spectramr.models.blocks.space_filling_curves import BeltramiSFCBlock
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term, graded_loss

logger = logging.getLogger(__name__)


class AdaptiveSFCHSSCStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """HSSC-style reconstruction with a learnable Beltrami SFC.

    The strategy attaches a :class:`BeltramiSFCBlock` to the
    reconstruction model and adds a Beltrami regularisation term to
    the standard L1 reconstruction loss. The SFC indices are passed
    to the model via ``kwargs['sfc_indices']`` for models that accept
    them; models that ignore the kwarg are still trained on the L1
    objective and the regulariser still constrains the SFC head.
    """

    capabilities = StrategyCapabilities(
        paradigm="adaptive_sfc_hssc",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    # parallel_compat: The SFC block is an owned module, DDP-wrapped and run via call_owned.
    parallel_compat = frozenset({"replicated"})

    #: The fixed-Hilbert control validates with one ``generator(x)`` forward.
    inference_family: ClassVar[str | None] = "reconstruction"

    #: The L1 fidelity is inline; every other declared image loss folds onto (recon, target).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    @classmethod
    def _learns_scan_order(cls, config: object) -> bool:
        training = config.training
        cfg = training.adaptive_sfc_hssc if training is not None else None
        return cfg is None or bool(cfg.learn_scan_order)

    @classmethod
    def resolve_inference_family(cls, config: object) -> str | None:
        """``reconstruction`` for the fixed order; a learned order lives outside the generator."""
        return None if cls._learns_scan_order(config) else cls.inference_family

    @classmethod
    def resolve_inference_requirement(cls, config: object) -> str | None:
        if cls._learns_scan_order(config):
            return (
                "It validates along the scan order of its strategy-owned Beltrami SFC head, "
                "which infer does not load."
            )
        return None

    @classmethod
    def owned_module_declarations(cls, config: object) -> tuple[tuple[str, str], ...]:
        cfg = getattr(config.training, "adaptive_sfc_hssc", None)
        if cfg is not None and not cfg.learn_scan_order:
            return super().owned_module_declarations(config)
        return (
            *super().owned_module_declarations(config),
            ("sfc", OWNED_MODULE),
        )

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        _inline_weight(declared_loss_weights(self.config), "l1", "l1", type(self).__name__)
        cfg = getattr(self.config.training, "adaptive_sfc_hssc", None)
        grid_size = int(getattr(cfg, "grid_size", 32)) if cfg else 32
        in_channels = int(getattr(cfg, "in_channels", 1)) if cfg else 1
        self.lambda_mu = float(getattr(cfg, "lambda_mu", 0.01)) if cfg else 0.01
        self.lambda_traj = float(getattr(cfg, "lambda_traj", 0.01)) if cfg else 0.01
        self.learn_scan_order = bool(getattr(cfg, "learn_scan_order", True)) if cfg else True
        logger.info("adaptive_sfc_hssc: learn_scan_order=%s", self.learn_scan_order)
        if not self.learn_scan_order:
            # Fixed-Hilbert control: the generator falls back to its Hilbert scan.
            self.sfc = None
            return
        self.sfc = BeltramiSFCBlock(grid_size=grid_size, in_channels=in_channels)
        if self.device is not None:
            self.sfc = self.sfc.to(self.device)
        # The Beltrami SFC head is learnable: register it for DDP, then put its
        # parameters on opt_g (else its regulariser gradients are never stepped).
        self.register_owned_module("sfc", self.sfc)
        opt = getattr(self.env, "opt_g", None)
        if opt is not None:
            existing = {p for g in opt.param_groups for p in g["params"]}
            new_params = [p for p in self.sfc.parameters() if p not in existing]
            if new_params:
                opt.add_param_group({"params": new_params})

    def _scan_order(
        self, input_batch: torch.Tensor, *, soft: bool = True
    ) -> dict[str, torch.Tensor]:
        # The Beltrami head sees the input resized to its grid; the reconstructor
        # sees the unrestricted input.
        gs = self.sfc.grid_size
        x_sfc = F.interpolate(input_batch, size=(gs, gs), mode="bilinear", align_corners=False)
        return self.call_owned("sfc", x_sfc, soft=soft)

    def _order_kwargs(self, sfc_out: dict[str, torch.Tensor], *, soft: bool) -> dict[str, Any]:
        # Only generators whose ``forward`` names the kwarg (or takes ``**kwargs``)
        # get the order; a strict ``forward(self, x)`` would raise. The soft
        # permutation carries the straight-through gradient to the μ-head.
        fwd = getattr(self.generator_model, "forward", self.generator_model)
        kwargs: dict[str, Any] = {}
        if _callable_accepts_kwarg(fwd, "sfc_indices"):
            kwargs["sfc_indices"] = sfc_out["indices"]
            if soft and _callable_accepts_kwarg(fwd, "sfc_soft_perm"):
                kwargs["sfc_soft_perm"] = sfc_out["soft_perm"]
        return kwargs

    def _validation_generator_forward(
        self, input_batch: torch.Tensor, batch_idx: int | None = None
    ) -> Any:
        """Validate along the same learned order the training step scans."""
        if self.sfc is None:
            return self.env.generator(input_batch)
        was_training = self.sfc.training
        self.sfc.eval()
        try:
            sfc_out = self._scan_order(input_batch, soft=False)
        finally:
            self.sfc.train(was_training)
        return self.env.generator(input_batch, **self._order_kwargs(sfc_out, soft=False))

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """The input, and along which order the model scans it when the order is learned."""
        context: dict[str, Any] = {"target": step.target_batch}
        if self.sfc is None:
            return PreparedInputs(step.input_batch, batch_context=context)
        context["sfc"] = sfc_out = self._scan_order(step.input_batch)
        return PreparedInputs(
            step.input_batch,
            forward_kwargs=self._order_kwargs(sfc_out, soft=True),
            batch_context=context,
        )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        recon = Term("adaptive_sfc_recon", graded_loss("l1"), "l1")
        if self.sfc is None:
            return (recon,)
        return (
            recon,
            Term(
                "adaptive_sfc_beltrami_reg",
                lambda ctx: shared_loss("beltrami_coefficient_energy")(
                    ctx.prepared.batch_context["sfc"]["mu"]
                ),
                self.lambda_mu,
            ),
            Term(
                "adaptive_sfc_trajectory_smoothness",
                lambda ctx: shared_loss("trajectory_spacing_l1")(
                    ctx.prepared.batch_context["sfc"]["phi"]
                ),
                self.lambda_traj,
            ),
        )


class ConformalDiffusionReconStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Diffusion reconstruction in conformally-mapped k-space.

    Forward pass: noise injection in k-space, denoising via the
    underlying generator, hard data-consistency step in conformal
    coordinates using :class:`ConformalDataConsistency`. The conformal
    Jacobian and mapped observation are supplied via the batch dict
    (``mask`` + ``conformal_jacobian``, populated by
    :class:`SFCConformalFMRIKeysWrapper` when the arm sets
    ``data.expose_conformal_jacobian: true``). Absent either key the
    strategy **raises** rather than silently running a vanilla MSE — the
    conformal DC step is the method claim (pitfall #16).

    Note: the shipped Jacobian is the identity map (``|Phi'(z)| = 1``),
    which makes the conformal DC mathematically identical to plain hard
    DC. A real non-Cartesian trajectory Jacobian is backlog; the raise
    guarantees the wiring is exercised even while the Jacobian is trivial.
    """

    capabilities = StrategyCapabilities(
        paradigm="conformal_diffusion_recon",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "It trains a denoiser on noised targets and defines no sampler."
    )

    # Training's generator call is not the one the default validation step makes (see base.py).
    default_validation_mirrors_training: ClassVar[bool] = False

    # parallel_compat: Builds no parameters (ConformalDataConsistency holds a float alpha); the
    # generator runs only through its wrapped forward.
    parallel_compat = frozenset({"replicated"})

    #: The MSE of the data-consistent recon against the target is inline; every other declared
    #: image loss folds onto the same pair.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l2"})
    folds_image_losses: ClassVar[bool | None] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        _inline_weight(declared_loss_weights(self.config), "l2", "l2", type(self).__name__)
        cfg = getattr(self.config.training, "conformal_diffusion_recon", None)
        alpha = float(getattr(cfg, "dc_alpha", 1.0)) if cfg else 1.0
        self.sigma_min = float(getattr(cfg, "sigma_min", 1e-2)) if cfg else 1e-2
        self.sigma_max = float(getattr(cfg, "sigma_max", 1.0)) if cfg else 1.0
        self.dc = ConformalDataConsistency(alpha=alpha)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        return noised_target(self, step.target_batch)

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        batch = step.extras.get("batch", {})
        recon = conformal_dc(self, prediction.output, step.input_batch, batch)
        return LossInputs(pred=recon, target=prepared.batch_context["target"])

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (Term("conformal_diffusion_dsm", graded_loss("l2"), "l2"),)


__all__ = [
    "AdaptiveSFCHSSCStrategy",
    "ConformalDiffusionReconStrategy",
]
