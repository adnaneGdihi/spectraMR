"""Low-Rank + Sparse Decomposition for Dynamic MRI (PR-12 / M4).

Plan: TODO/backlog_paradigm_expansion_roadmap.md §PR-12.

Robust-PCA splitting

    X = L + S    subject to    rank(L) ≤ r,    ‖S‖₁ small

solved with one inner ADMM step per training iteration:

- **Singular-value soft-thresholding (SVT)** on the temporal stack of
  predictions ⇒ low-rank component ``L``.
- **Element-wise soft-thresholding** on the residual ⇒ sparse
  component ``S``.

Both ``L`` and ``S`` are differentiable w.r.t. the network output (we
keep the SVT projection in the autograd graph through the closed-form
SVD-times-thresholded-singular-values reassembly).

Loss = parent recon fidelity
     + ``λ_n · ‖L‖_*``    (nuclear surrogate via the soft-thresholded SVs)
     + ``λ_s · ‖S‖_1``    (sparse residual)
     + ``λ_c · ‖X − (L+S)‖_F²``  (consistency)
"""

from __future__ import annotations

import functools
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm
from .engine.terms import PredictionTerm
from .reconstruction import ReconstructionTrainingStrategy


class LowRankSparseStrategy(ReconstructionTrainingStrategy):
    """Differentiable RPCA-style L+S decomposition."""

    #: Dynamic MRI: robust-PCA X = L + S (differentiable SVT on the temporal stack
    #: + sparse residual) is the canonical dynamic-MRI decomposition; the temporal
    #: stack is Axis.TEMPORAL, the profile's required axis.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="low_rank_sparse",
        workflows=frozenset({Regime.DYNAMIC}),
        tasks=frozenset({Task.RECONSTRUCTION}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    # Documented defaults (used only when ``training.low_rank_sparse`` is
    # absent from YAML). The authoritative values are read from the frozen
    # config in ``__init__`` and assigned to the instance — never mutate the
    # frozen TrainingSettings. See LowRankSparseTrainingConfigSchema.
    tau_low_rank: float = 0.05  # SVT threshold
    tau_sparse: float = 0.05  # soft-threshold on residual
    lambda_nuclear: float = 1e-3
    lambda_sparse: float = 1e-2
    lambda_consistency: float = 1e-3

    #: Knob names read from ``config.training.low_rank_sparse`` and stamped
    #: into provenance. Stable order keeps the logged knob-table reproducible.
    _RPCA_KNOBS: tuple[str, ...] = (
        "tau_low_rank",
        "tau_sparse",
        "lambda_nuclear",
        "lambda_sparse",
        "lambda_consistency",
    )

    def __init__(self, env: Any = None, device: Any = None, **kwargs: Any) -> None:
        super().__init__(env=env, device=device, **kwargs)
        # Read + validate + stamp the RPCA knobs (pitfall #15). The schema
        # (LowRankSparseTrainingConfigSchema) already enforces ``ge=0`` bounds
        # at load time, but we defend against a raw/duck-typed config block and
        # raise on a negative weight rather than degrade to the default
        # (pitfall #9 — no silent fallback).
        block = getattr(self.config.training, "low_rank_sparse", None)
        resolved: dict[str, float] = {}
        for name in self._RPCA_KNOBS:
            value = getattr(block, name, None) if block is not None else None
            if value is None:
                value = float(getattr(type(self), name))  # documented default
            else:
                value = float(value)
            if value < 0.0:
                raise ValueError(
                    f"LowRankSparseStrategy.{name} must be >= 0; got {value}. "
                    "Set a non-negative value in training.low_rank_sparse."
                )
            setattr(self, name, value)
            resolved[name] = value

        # Stamp the resolved knobs into provenance so an audit can confirm
        # which weights actually ran (the instance attrs above are the SSOT
        # the loss code reads; ``_resolved_rpca_knobs`` is the auditable record).
        self._resolved_rpca_knobs = resolved
        logging_service = getattr(self, "logging_service", None)
        if logging_service is not None:
            logging_service.log_info(
                "[LowRankSparseStrategy] resolved RPCA knobs: "
                + ", ".join(f"{k}={v:g}" for k, v in resolved.items())
            )

    def _svt(self, X: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Singular-value soft-threshold.  Returns (L, sum_svs_thresholded)."""
        u, s, vh = torch.linalg.svd(X, full_matrices=False)
        s_thresh = torch.relu(s - tau)
        return u @ torch.diag_embed(s_thresh) @ vh, s_thresh.sum()

    @staticmethod
    def _soft_threshold(x: torch.Tensor, tau: float) -> torch.Tensor:
        return x.sign() * torch.relu(x.abs() - tau)

    def _decompose(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """frames: (B, T, *) → returns dict with L, S, residual norms."""
        if frames.dim() < 4:
            return {
                "L": frames,
                "S": torch.zeros_like(frames),
                "nuclear": frames.new_tensor(0.0),
                "sparse": frames.new_tensor(0.0),
                "consistency": frames.new_tensor(0.0),
            }
        B = frames.shape[0]
        T = frames.shape[1]
        X = frames.flatten(start_dim=2)  # (B, T, D)
        L, sv_sum = self._svt(X, self.tau_low_rank)
        residual = X - L
        S = self._soft_threshold(residual, self.tau_sparse)
        gap = X - L - S
        consistency = shared_loss("l2")(gap, gap.new_zeros(()).expand_as(gap))
        return {
            "L": L.view_as(frames),
            "S": S.view_as(frames),
            "nuclear": shared_loss("mean_nuclear_norm")(sv_sum, n_frames=B * T),
            "sparse": shared_loss("l1")(S, S.new_zeros(()).expand_as(S)),
            "consistency": consistency,
        }

    def _plan_step(
        self, step: TrainingStepInput
    ) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        """The three weighted RPCA penalties of the step's graded prediction."""
        penalties = functools.cache(self._penalties)  # one SVD per step
        step, terms = super()._plan_step(step)
        return step, (
            *terms,
            PredictionTerm("loss_nuclear", lambda x: penalties(x)[0], self.lambda_nuclear),
            PredictionTerm("loss_sparse", lambda x: penalties(x)[1], self.lambda_sparse),
            PredictionTerm(
                "loss_ls_consistency", lambda x: penalties(x)[2], self.lambda_consistency
            ),
        )

    def _penalties(
        self, pred: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # X in X = L + S is the stack the reconstruction loss just graded: a second forward
        # would skip the mask and measurement the step hands the generator.
        if pred.dim() < 4 or pred.shape[1] < 2:
            raise ValueError(
                "low_rank_sparse decomposes a [B, T, H, W] prediction stack with T >= 2; got "
                f"{tuple(pred.shape)}."
            )
        comps = self._decompose(pred)
        return comps["nuclear"], comps["sparse"], comps["consistency"]
