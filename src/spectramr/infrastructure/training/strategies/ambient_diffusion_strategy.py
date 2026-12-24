r"""Ambient Diffusion reconstruction strategy — Phase B step 5.

Ambient Diffusion (Daras et al., NeurIPS 2023) learns a clean image prior from
*corrupted* data alone. For accelerated MRI (Aali et al., Ambient Diffusion
Posterior Sampling) the SSDU Λ/Θ split is lifted onto a diffusion model: the
network is trained, at every diffusion noise level, from the Λ-undersampled
measurement, and its clean-image estimate :math:`\hat{x}_0` is supervised on the
**held-out** Θ k-space via :class:`~spectramr.models.losses.ambient_consistency_loss.AmbientConsistencyLoss`.

The per-step objective is

.. math::
    \mathcal{L} = \underbrace{\lVert \boldsymbol{\epsilon}_\theta(x_t, t) -
    \boldsymbol{\epsilon} \rVert^2}_{\text{diffusion denoising}}
    + \lambda \underbrace{\lVert M_\Theta (F S\,\hat{x}_0 - \mathbf{y}) \rVert^2}_{\text{ambient consistency}} ,

with :math:`x_t = q_{\text{sample}}(A^{*}_\Lambda \mathbf{y}, t,
\boldsymbol{\epsilon})` and :math:`\hat{x}_0` recovered from the eps prediction.
At Θ-fraction 0 / noise → 0 the objective reduces to the SSDU held-out
residual, so Ambient provably generalizes SSDU onto a diffusion prior.

Inference is **A-DPS**: validation runs the score generator's posterior sampler
(``inference_sampler: dds``, ``DDSReconSampler``) once per batch, on the measurement and mask
the loader served, and scores it as SSDU is scored. The diffusion cascade is not used: it would
undersample the already undersampled batch again.

The network holds one complex image as ``[re, im]``, and the
coil maps relate it to every coil of the measurement. It needs a score / eps-prediction
generator (exposing ``_model_forward`` + ``_predict_start_from_noise``).
**The R=8 superiority reported on fastMRI is untested at 0.3T — do not advertise it.**
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, ClassVar

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.physics.multicoil_ei_operator import interleaved_to_complex
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.strategies.ambient_measurement import (
    AmbientMeasurement,
    ambient_image_metrics,
    declare_ambient_input,
    read_measurement,
    sample_image,
)
from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.mixins.validation_context import fold_depth
from spectramr.infrastructure.training.strategies.mixins.validation_objective import (
    validation_objective,
)
from spectramr.infrastructure.training.strategies.rng_streams import (
    strategy_generator,
    validation_sample_generators,
)
from spectramr.infrastructure.training.strategies.robust_ssdu import image_of
from spectramr.infrastructure.training.strategies.ssdu_strategy import (
    SSDUReconstructionStrategy,
    split_acquired_mask,
)
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws
from spectramr.models.losses.ambient_consistency_loss import ambient_consistency_residual

logger = logging.getLogger(__name__)


def ambient_diffusion_step(
    model_eps: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    predict_x0: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    q_sample: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    x_start: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Run one diffusion step and recover the clean-image estimate.

    Args:
        model_eps: ``(x_t, t) -> eps_pred`` (the score/eps network).
        predict_x0: ``(x_t, t, eps) -> x0`` (the schedule's eps→x₀ map).
        q_sample: ``(x_start, t, noise) -> x_t`` (forward diffusion).
        x_start: the Λ zero-filled surrogate clean image.
        t: diffusion timesteps.
        noise: the Gaussian noise injected by ``q_sample``.

    Returns:
        ``(eps_pred, x0_pred, x_t)``. ``x_t`` is returned rather than discarded
        because it is the tensor the network is fed, and the caller owes it to
        the debug-snapshot contract (non-negotiable 14): the strategy's
        ``first_steps/input_prepared`` is captured before any of this runs.
        Recomputing ``q_sample`` at the call site to recover it would duplicate
        work in the training loop for no reason (non-negotiable 9).
    """
    x_t = q_sample(x_start, t, noise)
    eps_pred = model_eps(x_t, t)
    x0_pred = predict_x0(x_t, t, eps_pred)
    return eps_pred, x0_pred, x_t


class AmbientDiffusionStrategy(DiffusionTrainingStrategy):
    """Reference-free diffusion reconstruction via the Ambient (SSDU-lifted) objective."""

    #: Loss ownership (issue #1918). Ambient-noise objective: mse_loss(eps_pred, noise) predicts the NOISE, not
    #: the target, so no declared image loss is computed here -- and the hook
    #: overrides DiffusionTrainingStrategy's without calling it or the computer.
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = False
    checkpointed_streams: ClassVar[tuple[str, ...]] = ("_ambient_rng",)
    #: The loader masks; validation scores one sample of that measurement, not a cascade.
    validation_reads_context_measurement = True
    feeds_measurement_adjoint: ClassVar[bool] = True
    passes_batch_to_metric_transform: ClassVar[bool] = True
    #: The zero-filled columns of the SSDU control this arm is compared with.
    _ZF_BASELINE_METRICS = SSDUReconstructionStrategy._ZF_BASELINE_METRICS
    kspace_line_saliency_forward: ClassVar[str] = "undeclared"

    @classmethod
    def validation_emits_rung_keys_only(cls, config: object) -> bool:
        return False

    @classmethod
    def builds_own_model_input_for(cls, config: Any) -> bool:
        """The network is handed the noised ``A^H y``, never the loader's coil channels."""
        return True

    @classmethod
    def standalone_infer_blocker(cls, config: object) -> str | None:
        return (
            "ambient diffusion samples from the batch's mask, measurement and coil maps inside "
            "its validation step; infer has no such builder"
        )

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)
        self._require_complex_measurement()
        cfg = getattr(self.config.training, "ambient", None) if self.config.training else None
        if cfg is not None:
            self.theta_fraction = float(cfg.theta_fraction)
            self.ambient_weight = float(cfg.ambient_weight)
            self.denoise_weight = float(cfg.denoise_weight)
            split_root: int | None = int(cfg.split_seed)
        else:
            self.theta_fraction = 0.4
            self.ambient_weight = 1.0
            self.denoise_weight = 1.0
            split_root = None
        self._split_root = split_root
        self._ambient_rng = strategy_generator("strategy_split", "ambient", split_root)
        logger.info(
            "AmbientDiffusionStrategy: theta_fraction=%.3g, ambient_weight=%.3g, "
            "denoise_weight=%.3g (source=%s)",
            self.theta_fraction,
            self.ambient_weight,
            self.denoise_weight,
            "config" if cfg is not None else "defaults",
        )

    def _require_complex_measurement(self) -> None:
        """Refuse a loader that combines coils to a magnitude image: it never delivers the complex ``y``."""
        from spectramr.infrastructure.validation.spec_card import derive_loader_output_domain

        if getattr(self.config, "data", None) is None:
            return
        if derive_loader_output_domain(self.config) != "kspace":
            raise ValueError(
                "AmbientDiffusionStrategy needs the complex measured k-space y, but this loader "
                "combines coils to a magnitude image (data.coils.processing_mode: rss_image), so "
                "batch['measured_kspace'] is absent. Declare data.coils.processing_mode: flatten "
                "and the `espirit_sensitivity` transform."
            )

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del target_batch, epoch  # Ambient is reference-free.
        measurement = read_measurement(kwargs.get("batch"), input_batch)
        return self._ambient_objective(measurement, declare_input=True)

    def _ambient_objective(
        self,
        measurement: AmbientMeasurement,
        *,
        declare_input: bool = False,
        split_generators: list[torch.Generator] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Split, noise, denoise and score: the one owner of the training and validation loss."""
        gen = unwrap_model(self.generator_model)
        for attr in ("_model_forward", "_predict_start_from_noise", "q_sample"):
            if not hasattr(gen, attr):
                raise ValueError(
                    f"AmbientDiffusionStrategy needs a score/eps generator exposing "
                    f"{attr!r} (e.g. score_based_diffusion); got {type(gen).__name__}."
                )

        y, acquired, maps = measurement
        # SSDU Λ/Θ split lifted onto the diffusion objective.
        lam, theta = split_acquired_mask(
            acquired,
            theta_fraction=self.theta_fraction,
            generator=None if split_generators else self._ambient_rng,
            sample_generators=split_generators,
        )
        # Λ zero-filled COMPLEX image surrogate, carried as [re, im] so F S x0 can match y.
        x_start = image_of(y, maps, lam)

        timesteps = torch.randint(0, int(gen.timesteps), (x_start.shape[0],), device=x_start.device)
        noise = torch.randn_like(x_start)
        eps_pred, x0_pred, x_t = ambient_diffusion_step(
            gen._model_forward,
            gen._predict_start_from_noise,
            gen.q_sample,
            x_start,
            timesteps,
            noise,
        )

        if declare_input:
            declare_ambient_input(self, x_t, x_start, acquired)

        denoise = torch.nn.functional.mse_loss(eps_pred, noise)
        coil_x0 = maps * interleaved_to_complex(x0_pred)
        consistency = ambient_consistency_residual(coil_x0, y, theta, weight=self.ambient_weight)
        total = self.denoise_weight * denoise + consistency
        return {
            "g_total_loss": total,
            "loss": total,
            "loss_diffusion_denoise": denoise.detach(),
            "loss_ambient_consistency": consistency.detach(),
        }

    def validation_batch_context(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, batch_data: Any
    ) -> dict[str, Any]:
        """The measurement ``_validation_forward`` samples from; the image capture reads it too."""
        del target_batch
        measurement = read_measurement(batch_data, input_batch)
        return {"measurement": measurement, "measured_kspace": measurement.y}

    def _measurement(self, context: dict[str, Any]) -> AmbientMeasurement:
        return context["measurement"]

    def _validation_forward(
        self, input_batch: torch.Tensor, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        del input_batch, kwargs  # the sampler starts from noise and the measurement
        return sample_image(unwrap_model(self.generator_model), self._measurement(batch_context))

    def _validation_loss(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        prediction: torch.Tensor | None,
        batch_context: dict[str, Any],
        batch_data: Any,
    ) -> torch.Tensor:
        """The training objective, each sample's split keyed by its own file and slice."""
        del input_batch, target_batch, prediction
        measurement = self._measurement(batch_context)
        rows = measurement.y.shape[0]
        splits = validation_sample_generators("ambient", batch_data, rows, self._split_root)
        return self._ambient_objective(measurement, split_generators=splits)["loss"]

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """One posterior sample per batch at the loader's own mask, scored as SSDU's image is."""
        self.generator_model.eval()
        batch_idx = kwargs.get("batch_idx")
        input_batch, target_batch = fold_depth(input_batch)[0], fold_depth(target_batch)[0]
        context = self.validation_batch_context(input_batch, target_batch, batch_data)
        with fixed_validation_draws(input_batch.device, batch_idx):
            prediction = self._validation_forward(input_batch, context)
        metrics = ambient_image_metrics(self, prediction, target_batch, context, batch_data)
        metrics["val_loss"] = validation_objective(
            self, input_batch, target_batch, prediction, context, batch_data, batch_idx=batch_idx
        )
        return metrics


__all__ = ["AmbientDiffusionStrategy", "ambient_diffusion_step"]
