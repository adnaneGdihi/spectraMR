"""HSSC — Hilbert State-Space k-space Completion strategy.

Implements ``IMPLEMENTATION_SPEC.md`` §8 (Phase 2): an autoregressive
Mamba-based k-space completion strategy that wraps existing primitives
into a single registered strategy.

Pipeline (matches Spec §8.1)::

    raw multi-coil k-space  →  SVD coil compression
                            →  Hilbert linearise
                            →  windowed BiMamba
                            →  inverse Hilbert
                            →  Hermitian-symmetry projection
                            →  data-consistency clamp
                            →  IFFT to image domain
                            →  loss

The batch input and target arrive as images; k-space for the Hermitian + DC steps is rebuilt
with ``fft2c``.

This strategy is intentionally minimal: it composes the existing
``HilbertOrder``, ``MambaBlock``, FFT ops, and ``UnifiedReconstructionLossComputer``
into the spec's Hermitian-projected DC-clamped pipeline. The model
itself is provided via the standard ``env.generator`` slot — any
sequence model that consumes ``(B, T, F)`` tokens works.

References
----------
* IMPLEMENTATION_SPEC.md §8 (Phase 2 — HSSC).
* A. Gu, T. Dao, "Mamba: Linear-time sequence modeling with selective
  state spaces," arXiv:2312.00752, 2023.
* J. Skilling, "Programming the Hilbert curve," AIP Conf. Proc. 707,
  2004.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.dc_settings import resolve_effective_dc
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.hermitian import enforce_hermitian
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    LossTerm,
    Prediction,
    PreparedInputs,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
    own_loss_computer,
)
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.infrastructure.training.strategies.mixins.utils import interleave_complex_channels
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers import UnifiedReconstructionLossComputer


class HSSCStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Hilbert State-Space k-space Completion (Spec §8).

    The **registered generator model** owns the sequence-to-sequence map,
    including the Hilbert linearisation / inverse and the windowed BiMamba
    encoder (see ``models/generators/hilbert_mamba_generators.py``,
    IMPLEMENTATION_SPEC §8.3). This strategy wraps that model with the
    physics scaffolding around it:

    * Hermitian-symmetry projection :math:`\\hat\\kappa \\leftarrow
      (\\hat\\kappa + \\overline{\\hat\\kappa^*})/2`
    * Hard data-consistency clamp ``where(mask, k_obs, k_hat)``
    * Composite loss = complex k-space MSE + α · image-domain (1 − SSIM)
    """

    capabilities = StrategyCapabilities(paradigm="hssc", lifecycle_stage=LifecycleStage.OBJECTIVE)

    #: Validation is one ``generator(x)`` forward graded as an image, which this family runs.
    inference_family: ClassVar[str | None] = "reconstruction"

    forwards_loss_components: ClassVar[bool] = True

    #: ``UnifiedReconstructionLossComputer`` folds the declared image-loss list.
    folds_image_losses: ClassVar[bool] = True

    def __init__(self, env=None, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        self.loss_computer = UnifiedReconstructionLossComputer(
            config=self.config,
            device=self.device,
        )

    def _setup_strategy_specific_components(self) -> None:
        return

    def _hermitian_project(self, k: torch.Tensor) -> torch.Tensor:
        """``k ← (k + conj(k[-f])) / 2``: projects onto real images (``x → Re x``).

        The partner of index ``j`` on the centred grid is ``(N - j) mod N``; a plain
        ``flip`` pairs ``f`` with ``-f - 1`` and twists real images (#2408).
        """
        if not torch.is_complex(k):
            return k
        return enforce_hermitian(k)

    def _data_consistency(
        self,
        k_hat: torch.Tensor,
        k_obs: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Hard DC: trust observed k-space inside the mask, model elsewhere."""
        return torch.where(mask.bool(), k_obs, k_hat)

    @staticmethod
    def _as_complex(t: torch.Tensor, what: str) -> torch.Tensor:
        """Complex view of an image tensor: complex stays, real-interleaved pairs are paired."""
        if torch.is_complex(t):
            return t
        if t.shape[1] % 2:
            msg = f"HSSC {what} has {t.shape[1]} real channels; need (real, imag) pairs."
            raise ValueError(msg)
        return torch.complex(t[:, 0::2], t[:, 1::2])

    @staticmethod
    def _require_mask(batch: Any) -> torch.Tensor:
        mask = read_batch_field(batch, "mask")
        if mask is None:
            # The sampling mask is authoritative; inferring it from non-zero k-space would
            # mislabel sampled-but-zero bins and corrupt the hard DC clamp.
            msg = (
                "HSSCStrategy requires an explicit k-space sampling mask on the batch "
                "(batch['mask']); refusing to infer it from non-zero k-space entries."
            )
            raise ValueError(msg)
        return mask

    @property
    def _dc_enabled(self) -> bool:
        """Whether the arm's declared ``physics.data_consistency`` applies the clamp."""
        return resolve_effective_dc(self.config).enabled

    def _measurement(self, input_batch: torch.Tensor, batch: Any) -> torch.Tensor:
        """The batch's measured k-space, else ``fft2c`` of the zero-filled input (equal on the mask)."""
        measured = read_batch_field(batch, "measured_kspace")
        if measured is None:
            return fft2c(self._as_complex(input_batch, "input"))
        measured = self._as_complex(measured.to(input_batch.device), "measured_kspace")
        expected = (input_batch.shape[0], input_batch.shape[1] // 2, *input_batch.shape[2:])
        if tuple(measured.shape) != expected:
            msg = f"HSSC measured_kspace {tuple(measured.shape)} does not match the input {tuple(input_batch.shape)}."
            raise ValueError(msg)
        return measured

    def _reconstruct(self, input_batch: torch.Tensor, batch: Any) -> torch.Tensor:
        """Generator + Hermitian projection + (declared) hard DC, as a real-interleaved image."""
        pred = self.env.generator(input_batch)
        k_hat = self._hermitian_project(fft2c(self._as_complex(pred, "prediction")))
        if self._dc_enabled:
            mask = self._require_mask(batch).to(input_batch.device)
            k_hat = self._data_consistency(k_hat, self._measurement(input_batch, batch), mask)
        return interleave_complex_channels(ifft2c(k_hat))

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Grade the same Hermitian + DC reconstruction training optimises, against the image target."""
        if not self.validation_metrics_computer.get_metric_names():
            return {}
        if self._dc_enabled:
            self._require_mask(batch_data)
        self.env.generator.eval()
        input_batch = input_batch.to(self.device, non_blocking=True)
        target_batch = target_batch.to(self.device, non_blocking=True)
        input_batch = validation_prepared_input(self, input_batch)
        input_batch, target_batch = self._validation_chained_pair(input_batch, target_batch)
        output = self._reconstruct(input_batch, batch_data)
        metrics = self._score_validation_output(output, self._ensure_image_domain_target(target_batch))
        self.env.generator.train()
        return metrics

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        context = {"batch": step.extras.get("batch"), "target": step.target_batch}
        return PreparedInputs(step.input_batch, batch_context=context)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        return Prediction(self._reconstruct(prepared.model_input, prepared.batch_context["batch"]))

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        # The base input preparation delivers an IMAGE (ifft2c applied); the loader's target is
        # still k-space, so it is brought to the image domain here (interleaved layout).
        target = self._ensure_image_domain_target(prepared.batch_context["target"])
        return LossInputs(pred=prediction.output, target=interleave_complex_channels(target))

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return ()

    _step_computer = own_loss_computer


__all__ = ["HSSCStrategy"]
