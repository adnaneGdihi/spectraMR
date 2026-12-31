"""Multi-echo B0 field-fit strategy (audit 2026-07 I1).

Physics-in-the-loop B0 estimation. The generator refines the noisy complex
multi-echo input; the **differentiable** analytic fit
``infrastructure.physics.b0_mapping`` (conjugate-product phase difference +
Tikhonov CG — the SSOT) recovers ΔB0 in Hz from the first two refined echoes;
and the field is graded against a reference ``b0_map`` with ``B0FieldRMSE``.

Contrast with :class:`~spectramr.infrastructure.training.strategies.b0_mapping_strategy.B0MappingStrategy`,
which despite its name is a deformable image registration and never produces a Hz
field. Here the physics fit is a genuine layer in the training loop (gradient
flows through the phase-difference + Tikhonov solve back to the generator) and
the headline metric measures the claimed physical quantity (Hz), closing the
metric↔claim gap (pitfall #18) and the facade (pitfall #16).

Batch contract:
    - model input: complex multi-echo images as ``[B, 2E, H, W]`` (real/imag
      interleaved per echo) or a complex ``[B, E, H, W]`` tensor, E ≥ 2.
    - ``batch['b0_map']``: reference off-resonance field, Hz, ``[B, 1, H, W]``
      (or a real ``target_batch``). Required — the fit has nothing to be graded
      against otherwise, so its absence fails loud.
    - ``batch['target_echoes']`` (optional): clean complex echoes for the
      echo-consistency term (only when ``lambda_echo > 0``).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.core.metrics.b0_field_rmse import B0FieldRMSE
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.b0_mapping import estimate_b0_tikhonov
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term, ValueTerm


class MultiEchoB0FitStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Physics-in-the-loop multi-echo B0 field fit (the real B0 estimator)."""

    inference_requires: ClassVar[str | None] = (
        "Its generator refines a B0 field map from multi-echo data; the output is not "
        "an image."
    )

    # Computes its own objective and reads no `losses:` block, so an empty builder stack
    # is the design (LossBuilder.validate) and any declared image loss is a decoy.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False

    #: Quantitative MRI: the differentiable b0_mapping fit (phase difference +
    #: Tikhonov CG) is a real layer in the training loop and yields the claimed
    #: physical quantity, dB0 in Hz, graded by B0FieldRMSE. Requires E >= 2 echoes
    #: (Axis.ECHO -- exactly what the quantitative profile requires) and raises
    #: otherwise. Contrast B0MappingStrategy, which is deliberately UNTAGGED: its
    #: own docstring records that it never produces a Hz field.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="multi_echo_b0_fit",
        workflows=frozenset({Regime.QUANTITATIVE}),
        tasks=frozenset({Task.PARAMETER_MAPPING}),
        emitted_metrics=frozenset({"val_b0_field_rmse"}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    def _setup_strategy_specific_components(self) -> None:
        cfg = getattr(self.config.training, "multi_echo_b0_fit", None)
        if cfg is None:
            raise ValueError(
                "MultiEchoB0FitStrategy requires training.multi_echo_b0_fit "
                "(at least t_shift, the readout time-shift ΔTE in seconds)."
            )
        self._t_shift = float(cfg.t_shift)
        self._gamma = float(cfg.gamma)
        self._max_cg = int(cfg.max_cg_iterations)
        self._lambda_field = float(cfg.lambda_field)
        self._lambda_echo = float(cfg.lambda_echo)
        self._b0_metric = B0FieldRMSE()

    @staticmethod
    def _as_complex_echoes(refined: torch.Tensor) -> torch.Tensor:
        """``[B, 2E, H, W]`` real/imag-interleaved (or ``[B, E, H, W]`` complex)
        -> ``[B, E, H, W]`` complex, with E ≥ 2 enforced."""
        if torch.is_complex(refined):
            echoes = refined
        else:
            if refined.dim() != 4 or refined.shape[1] % 2 != 0:
                raise ValueError(
                    "MultiEchoB0FitStrategy expects real echoes as [B, 2E, H, W] "
                    "(real/imag interleaved per echo) or a complex [B, E, H, W]; "
                    f"got shape {tuple(refined.shape)}."
                )
            b, c, h, w = refined.shape
            r = refined.reshape(b, c // 2, 2, h, w)
            echoes = torch.complex(r[:, :, 0], r[:, :, 1])
        if echoes.shape[1] < 2:
            raise ValueError(
                "MultiEchoB0FitStrategy needs >= 2 echoes for the phase-difference "
                f"fit; got {echoes.shape[1]}."
            )
        return echoes

    def _fit_b0(self, echoes: torch.Tensor) -> torch.Tensor:
        """Analytic ΔB0 (Hz) from the first two echoes, in the GRE convention.

        ``Δf = +angle(E2 · conj(E1)) / (2π·ΔTE)`` with the global offset kept, the
        convention of the reference map (``extract_oracle_bssfp.b0_hz_from_dual_echo``).
        ``phase_difference`` is not used: its per-image median centring drops the mean
        off-resonance. ``estimate_b0_tikhonov`` uses the readout-shift sign
        (alpha = -2π·t_shift) and is linear in φ, so negating its output gives alpha = +2π·ΔTE.
        It is written per image (squeeze), so the CG solve loops over the batch.
        """
        phi = torch.angle(echoes[:, 1:2] * torch.conj(echoes[:, 0:1]))
        maps = [
            -estimate_b0_tikhonov(
                phi[b : b + 1],
                self._t_shift,
                gamma=self._gamma,
                max_cg_iterations=self._max_cg,
            )
            for b in range(echoes.shape[0])
        ]
        return torch.cat(maps, dim=0)  # [B, 1, H, W] real Hz

    @staticmethod
    def _resolve_reference(batch: Any, target_batch: Any) -> torch.Tensor | None:
        ref = read_batch_field(batch, "b0_map")
        if isinstance(ref, torch.Tensor):
            return ref
        # A real target_batch may carry the Hz reference directly.
        if isinstance(target_batch, torch.Tensor) and not torch.is_complex(target_batch):
            return target_batch
        return None

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """The weighted field MSE and, when weighted, the echo consistency."""
        field = Term(
            "loss_b0_field_mse",
            lambda ctx: self._field_mse(ctx.graded.pred, ctx.target),
            self._lambda_field,
        )
        if self._lambda_echo <= 0.0:
            return (field,)
        return (field, ValueTerm("loss_echo", self._echo_term, self._lambda_echo))

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        echoes = self._as_complex_echoes(self.generator_model(prepared.model_input))
        return Prediction(self._fit_b0(echoes), intermediates=[echoes])  # [B, 1, H, W] Hz

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        reference = self._resolve_reference(step.batch, step.target_batch)
        if reference is None:
            raise ValueError(
                "MultiEchoB0FitStrategy requires a reference B0 field (Hz) as "
                "batch['b0_map'] (or a real target_batch); none was provided, so "
                "the field fit has nothing to be graded against."
            )
        return LossInputs(pred=prediction.output, target=reference)

    def _echo_term(self, ctx: StepContext) -> torch.Tensor:
        return self._echo_l1(ctx.prediction.intermediates[0], ctx.step.batch)

    @staticmethod
    def _field_mse(b0_pred: torch.Tensor, b0_ref: torch.Tensor) -> torch.Tensor:
        return shared_loss("l2")(b0_pred, b0_ref.float())

    def _echo_l1(self, echoes: torch.Tensor, batch: Any) -> torch.Tensor:
        target = read_batch_field(batch, "target_echoes")
        if not isinstance(target, torch.Tensor):
            raise ValueError(
                "MultiEchoB0FitStrategy: lambda_echo>0 requires "
                "batch['target_echoes'] (clean complex echoes) for the "
                "echo-consistency term."
            )
        return shared_loss("l1")(echoes, self._as_complex_echoes(target))

    def _objective(
        self, echoes: torch.Tensor, b0_pred: torch.Tensor, b0_ref: torch.Tensor, batch: Any
    ) -> torch.Tensor:
        """``val_loss``: the training terms' weighted sum."""
        total = self._lambda_field * self._field_mse(b0_pred, b0_ref)
        if self._lambda_echo > 0.0:
            total = total + self._lambda_echo * self._echo_l1(echoes, batch)
        return total

    @torch.no_grad()
    def validation_step(
        self, input_batch: torch.Tensor, target_batch: Any = None, **kwargs: Any
    ) -> dict[str, float]:
        batch = kwargs.get("batch")
        refined = self.generator_model(validation_prepared_input(self, input_batch))
        echoes = self._as_complex_echoes(refined)
        b0_pred = self._fit_b0(echoes)
        b0_ref = self._resolve_reference(batch, target_batch)
        metrics: dict[str, float] = {}
        if isinstance(b0_ref, torch.Tensor):
            # B0FieldRMSE refuses to grade a complex tensor as a field (returns
            # NaN), so b0_pred (real Hz) is the only thing it will score — the
            # metric measures exactly the claimed physical quantity.
            rmse = float(self._b0_metric(b0_pred, b0_ref.float()))
            metrics["val_b0_field_rmse"] = rmse
            metrics["val_loss"] = float(self._objective(echoes, b0_pred, b0_ref, batch))
        return metrics
