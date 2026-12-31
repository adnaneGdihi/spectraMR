"""Bloch-Consistent Self-Supervised Denoising (ULF-PR-7 / II.4).

Plan: TODO/backlog_ulf_radiologist_acceptance_roadmap.md §ULF-PR-7.

Self-supervised denoising for ULF where ground-truth low-noise images
are unavailable. The trick: any clean image must satisfy the Bloch
signal-synthesis equation across multiple acquisitions of the *same*
subject with different (TR, TE, FA, B0). The strategy:

1. Forward the noisy multi-contrast input through a **parameter-map**
   model that emits a ``{'t1','t2','pd'}`` dict.
2. Use ``BlochSignalSynthesisConsistencyLoss`` to re-synthesise the
   per-contrast magnitudes from those maps and penalise the deviation
   from the observed contrasts (the maps must jointly explain every
   contrast, which is the self-supervision signal).

Data contract (all required when the Bloch objective runs):
``batch['observed_contrasts']`` ``[B, N_c, H, W]`` and
``batch['acquisition_params']`` (a list of per-contrast
``{TR_ms, TE_ms, FA_deg}``). If the generator returns a single tensor
(a plain image denoiser) the forward-synthesis loss cannot be computed
and the strategy fails loud (it does not silently degrade — NN#3).

The Noise2Noise decorrelation regulariser from the original plan needs
two independent noisy draws of the same subject; it is not wired yet
and is intentionally omitted rather than faked.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar, cast

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.bloch_signal_synthesis_consistency_loss import split_t1_t2_pd
from spectramr.models.losses.registry import create_loss

from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term
from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)


class BlochConsistentDenoisingStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Self-supervised Bloch-consistent denoiser."""

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="bloch_consistent_denoising", workflows=None
    )

    #: Loss ownership (issue #1918). Bloch-consistency terms only; the hook overrides ReconstructionTrainingStrategy's
    #: without calling super() or the fold, so nothing from losses.image_losses runs.
    required_losses: ClassVar[Mapping[str, str]] = {
        "bloch_signal_synthesis_consistency": "image_losses",
    }
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        try:
            from spectramr.models.losses.bloch_signal_synthesis_consistency_loss import (
                BlochSignalSynthesisConsistencyLoss,
            )

            self._bloch = cast(
                BlochSignalSynthesisConsistencyLoss,
                create_loss("bloch_signal_synthesis_consistency"),
            ).to(self.device)
        except ImportError as e:
            # NN#3 / pitfall #10: the strategy's defining physics objective is
            # the Bloch consistency term. Silently dropping it to ``None`` and
            # degrading to plain ReconstructionTrainingStrategy losses would be
            # a silent fallback that contradicts the strategy name and the
            # advertised training mode. Fail loudly instead.
            raise RuntimeError(
                "BlochConsistentDenoisingStrategy requires "
                "BlochSignalSynthesisConsistencyLoss but the import failed. "
                "Ensure spectramr.models.losses.bloch_signal_synthesis_consistency_loss "
                "is installed. (NN#3: no silent fallback to plain reconstruction.)"
            ) from e

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """The Bloch self-consistency alone: Noise2Noise needs paired draws no batch supplies."""
        return (Term("loss_bloch", self._bloch_consistency, "bloch_signal_synthesis_consistency"),)

    def _bloch_consistency(self, ctx: StepContext) -> torch.Tensor:
        assert self._bloch is not None
        t1, t2, pd = ctx.prediction.intermediates
        return self._bloch(
            t1,
            t2,
            pd,
            observed_contrasts=ctx.prepared.model_input,
            acquisition_params=ctx.prepared.batch_context["acquisition_params"],
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        if getattr(self.env, "generator", None) is None:
            raise RuntimeError(
                "bloch_consistent_denoising strategy: env.generator is None — "
                "the DI container did not produce a generator. Check the "
                "ModelBuilder wiring."
            )
        if self._bloch is None:
            # The Bloch term is the strategy: a plain denoiser under this name is a facade.
            raise RuntimeError(
                "bloch_consistent_denoising: the Bloch signal-synthesis loss "
                "failed to construct, so the strategy's defining objective "
                "cannot be computed. Fix the loss wiring rather than running "
                "this arm as a plain denoiser."
            )
        observed = read_batch_field(batch, "observed_contrasts")
        if observed is None:
            raise ValueError(
                "bloch_consistent_denoising requires batch['observed_contrasts'] "
                "of shape [B, N_c, H, W] to run the Bloch signal-synthesis "
                "consistency loss, but the batch supplies "
                f"{sorted(k for k in batch) if isinstance(batch, dict) else type(batch).__name__!r}. "
                "Supply a qMRI multi-contrast dataset that emits the key, or use "
                "a training_mode whose objective does not need it."
            )
        acq = read_batch_field(batch, "acquisition_params")
        return PreparedInputs(observed, batch_context={"acquisition_params": acq})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        observed = prepared.model_input
        pred: Any = self.env.generator(observed)
        # The loss is a forward model of (T1, T2, PD); an image denoiser gives it nothing to render.
        if not isinstance(pred, dict):
            raise NotImplementedError(
                "BlochConsistentDenoisingStrategy needs the generator to emit a "
                "{'t1','t2','pd'} parameter-map dict, plus "
                "batch['observed_contrasts'] [B, N_c, H, W] and "
                "batch['acquisition_params'] (per-contrast TR/TE/FA), to compute "
                "the Bloch signal-synthesis consistency loss. The generator "
                "returned a single tensor (an image denoiser), which this "
                "forward-synthesis loss cannot consume. Use a parameter-map "
                "model (cf. OneShotMultiParameterStrategy) or a different "
                "training_mode."
            )
        if prepared.batch_context["acquisition_params"] is None or not (
            isinstance(observed, torch.Tensor) and observed.dim() == 4
        ):
            raise ValueError(
                "BlochConsistentDenoisingStrategy requires "
                "batch['acquisition_params'] (list of per-contrast "
                "{TR_ms, TE_ms, FA_deg}) and batch['observed_contrasts'] of "
                "shape [B, N_c, H, W]."
            )
        t1, t2, pd = split_t1_t2_pd(pred)
        return Prediction(pd, intermediates=[t1, t2, pd])
