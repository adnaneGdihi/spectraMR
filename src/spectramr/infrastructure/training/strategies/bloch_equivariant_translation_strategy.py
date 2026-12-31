"""Bloch-equivariant cross-field translation — Idea 3.

Trains a translator ``B_θ`` (any registered ULF→HF generator) under
three branches:

1. **Supervised** — paired ULF/HF data with standard pixel-fidelity (L1).
2. **Unpaired Bloch-equivariant** — sample tissue parameters q from a
   parametric atlas, simulate ``F^B_ULF(q)`` and ``F^B_HF(q)`` via the
   differentiable Bloch operator, and minimise the residual
   ``‖B_θ(F^B_ULF(q)) − F^B_HF(q)‖²``.
3. **Cycle** — kept but downweighted by 10× (Eq. (1) is strictly
   stronger; see plan §Phase 3 Idea 3).
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.physics.differentiable_bloch import DifferentiableBlochLayer
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.losses.registry import create_loss

from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term, graded_loss

logger = logging.getLogger(__name__)


class _TissueAtlas:
    """Parametric mixture over white / grey matter, CSF, fat, muscle."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        # (M0, T1_ms, T2_ms) prototypes at 3 T (Stanisz et al. 2005-ish).
        self.prototypes = torch.tensor(
            [
                [0.85, 1100.0, 80.0],  # WM
                [0.95, 1500.0, 90.0],  # GM
                [1.00, 4000.0, 1800.0],  # CSF
                [0.70, 350.0, 70.0],  # fat
                [0.80, 900.0, 50.0],  # muscle
            ],
            dtype=torch.float32,
        )

    def sample(self, n: int, sigma: float = 0.05) -> torch.Tensor:
        """Sample n points from the mixture; returns [n, 3] (M0, T1, T2)."""
        idx = torch.randint(0, self.prototypes.shape[0], (n,))
        protos = self.prototypes[idx]
        noise = torch.randn_like(protos) * sigma * protos.abs()
        samples = (protos + noise).clamp(min=1e-3)
        # Enforce T2 ≤ T1.
        samples[..., 2] = torch.minimum(samples[..., 2], samples[..., 1])
        return samples.to(self.device, non_blocking=True)


class BlochEquivariantTranslationStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Cross-field translator with a Bloch-equivariance unpaired branch."""

    capabilities = StrategyCapabilities(
        paradigm="bloch_equivariant_translation",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    #: Validation is one ``generator(x)`` forward graded as an image, which this family runs.
    inference_family: ClassVar[str | None] = "reconstruction"

    #: The paired L1 is inline at its list weight; the Bloch-equivariance and cycle branches are
    #: weighted by ``training.bloch_equivariant_translation``. Every other declared image loss
    #: folds onto the paired (prediction, target).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        self._declared_weights = declared_loss_weights(self.config)
        weight = self._declared_weights.get("l1")
        if weight is None:
            raise ValueError(
                "BlochEquivariantTranslationStrategy computes an inline L1 term whose weight "
                "lives on losses.image_losses: declare `- {name: l1, weight: <w>}`."
            )
        if "bloch_equivariance_residual" in self._declared_weights:
            raise ValueError(
                "losses.image_losses declares bloch_equivariance_residual, but its weight is "
                "training.bloch_equivariant_translation.lambda_bloch_eq. Remove the entry."
            )
        self.lambda_l1 = float(weight)
        self.bloch_eq_loss = create_loss("bloch_equivariance_residual")
        bet = getattr(self.config.training, "bloch_equivariant_translation", None)
        # Field-strength dependent T1/T2 scalings — first-order approximation
        # to the Marques et al. (2019) literature.
        self.t1_scale_ulf = float(getattr(bet, "t1_scale_ulf", 0.30)) if bet else 0.30
        self.t2_scale_ulf = float(getattr(bet, "t2_scale_ulf", 1.05)) if bet else 1.05
        self.tr_ulf = float(getattr(bet, "tr_ulf", 8.0)) if bet else 8.0
        self.tr_hf = float(getattr(bet, "tr_hf", 8.0)) if bet else 8.0
        self.te_ulf = float(getattr(bet, "te_ulf", 4.0)) if bet else 4.0
        self.te_hf = float(getattr(bet, "te_hf", 4.0)) if bet else 4.0
        alpha = float(getattr(bet, "flip_angle_deg", 15.0)) if bet else 15.0
        self.flip_angle_rad = alpha * 3.14159265 / 180.0
        self.lambda_eq = float(getattr(bet, "lambda_bloch_eq", 1.0)) if bet else 1.0
        self.lambda_cycle = float(getattr(bet, "lambda_cycle", 0.1)) if bet else 0.1
        self.unpaired_patch = int(getattr(bet, "unpaired_patch", 32)) if bet else 32
        # The Bloch simulation runs under no_grad, so checkpointing it saves nothing.
        if bet is not None and bool(getattr(bet, "enable_bloch_checkpoint", False)):
            raise ValueError(
                "training.bloch_equivariant_translation.enable_bloch_checkpoint has no effect: "
                "the simulated pair is built under torch.no_grad(). Remove it."
            )
        self.bloch = DifferentiableBlochLayer().to(self.device)
        self.atlas = _TissueAtlas(device=self.device)

    def _simulate_pair(self, n_voxels: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Simulate (ULF_image, HF_image) of shape [B=1, 1, H, W] from atlas."""
        H = self.unpaired_patch
        n = H * H
        q = self.atlas.sample(n).reshape(1, 1, H, H, 3)
        M0 = q[..., 0]
        T1 = q[..., 1]
        T2 = q[..., 2]

        # ``full`` fills on the device; ``torch.tensor(..., device=)`` is a blocking copy.
        alpha = torch.full((), self.flip_angle_rad, device=self.device)

        def _forward(t1: torch.Tensor, t2: torch.Tensor, tr: float, te: float) -> torch.Tensor:
            return self.bloch(
                t1_map=t1,
                t2_map=t2,
                pd_map=M0,
                tr=tr,
                te=te,
                flip_angle_rad=alpha,
                b0_map=None,
                b1_map=None,
            )

        # T2 cannot exceed T1 at either field; the two scales alone put CSF past it.
        t1_ulf = T1 * self.t1_scale_ulf
        ulf_img = _forward(
            t1_ulf.contiguous(),
            torch.minimum(T2 * self.t2_scale_ulf, t1_ulf).contiguous(),
            self.tr_ulf,
            self.te_ulf,
        )
        hf_img = _forward(T1, T2, self.tr_hf, self.te_hf)
        return ulf_img.real if torch.is_complex(ulf_img) else ulf_img, (
            hf_img.real if torch.is_complex(hf_img) else hf_img
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """The paired forward, the unpaired Bloch-simulated one, and the cycle one."""
        x, target_batch = prepared.model_input, prepared.batch_context["target"]
        hf_pred = self.generator_model(x)
        with torch.no_grad():
            ulf_sim, hf_sim = self._simulate_pair(self.unpaired_patch**2)
        from_sim = self.generator_model(ulf_sim.to(x.device))
        # Downweighted cycle branch (placeholder: identity through the same model).
        # At weight 0 it is only logged, so it needs no backward.
        with nullcontext() if self.lambda_cycle else torch.no_grad():
            cycle = self.generator_model(target_batch)
        return Prediction(hf_pred, intermediates=[from_sim, hf_sim.to(x.device), cycle])

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (
            Term("bloch_eq_supervised", graded_loss("l1"), "l1"),
            Term("bloch_eq_residual", self._bloch_residual, self.lambda_eq),
            Term("bloch_eq_cycle", self._cycle_residual, self.lambda_cycle),
        )

    def _bloch_residual(self, ctx: StepContext) -> torch.Tensor:
        from_sim, hf_sim, _ = ctx.prediction.intermediates
        return self.bloch_eq_loss(from_sim, hf_sim)["bloch_equivariance_residual"]

    def _cycle_residual(self, ctx: StepContext) -> torch.Tensor:
        return shared_loss("l1")(ctx.prediction.intermediates[2], ctx.target)


__all__ = ["BlochEquivariantTranslationStrategy"]
