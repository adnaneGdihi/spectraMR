r"""DL-BAE -- dispersion-latent Bloch autoencoder training (M4).

Trains :class:`~spectramr.models.physics_ae.disp_bloch_ae.DispersionBlochAutoencoder`
under two terms:

.. math::

   \mathcal L = \lambda_{\mathrm{DC}}\,\mathcal L_{\mathrm{DC}}
              + \lambda_{\mathrm{mono}}\,\mathcal L_{\mathrm{mono}} ,

the multi-field data consistency that forces one field-invariant latent to
explain every observed field, and the :math:`\partial T_1/\partial B_0 \ge 0`
hinge that keeps the recovered dispersion physical.
"""

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term
from .listed_loss_build import build_listed_losses
from .loss_folding import declared_loss_weights
from .reconstruction import ReconstructionTrainingStrategy


class DispersionBlochAEStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train the dispersion-latent Bloch autoencoder (DL-BAE, M4)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="dispersion_bloch_ae", workflows=None
    )

    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset(
        {"multifield_data_consistency", "dispersion_monotonicity"}
    )

    #: Both physics terms are computed inline at the weights in
    #: ``training.dispersion_bloch_ae``; the fold skips them so a declared
    #: ``image_losses`` entry is not added a second time (#1710).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset(
        {"multifield_data_consistency", "dispersion_monotonicity"}
    )
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        """Bind the ``training.dispersion_bloch_ae`` block and build the loss modules."""
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "dispersion_bloch_ae", None)
        if cfg is None:
            raise ValueError(
                "DispersionBlochAEStrategy requires a `training.dispersion_bloch_ae` "
                "config block (schema DispersionBlochAEConfig). Declare it "
                "in the arm YAML."
            )
        # losses.* owns a weight it declares; the block weight stands only where it declares none.
        declared = declared_loss_weights(self.config)
        self._dlbae_dc_weight = float(
            declared.get(
                "multifield_data_consistency", getattr(cfg, "data_consistency_weight", 1.0)
            )
        )
        self._dlbae_mono_weight = float(
            declared.get("dispersion_monotonicity", getattr(cfg, "monotonicity_weight", 1.0))
        )
        built = build_listed_losses(
            self.config.losses,
            ("multifield_data_consistency", "dispersion_monotonicity"),
            self.device,
        )
        self._dlbae_data_consistency = built["multifield_data_consistency"]
        self._dlbae_monotonicity = built["dispersion_monotonicity"]

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (
            Term(
                "loss_multifield_data_consistency",
                self._data_consistency_loss,
                self._dlbae_dc_weight,
            ),
            Term(
                "loss_dispersion_monotonicity",
                self._monotonicity_loss,
                self._dlbae_mono_weight,
            ),
        )

    def _data_consistency_loss(self, ctx: StepContext) -> torch.Tensor:
        return self._dlbae_data_consistency(ctx.graded.pred, ctx.target)

    def _monotonicity_loss(self, ctx: StepContext) -> torch.Tensor:
        r"""The :math:`\partial T_1/\partial B_0\ge0` hinge on the model's field grid."""
        model = self.env.generator
        t1_maps, _ = model.relaxation_maps(ctx.prediction.intermediates[0])
        return self._dlbae_monotonicity(t1_maps, getattr(model, "fields", None))

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        if "input" not in batch:
            raise KeyError(
                f"DL-BAE requires the multi-field stack under batch key 'input'; "
                f"got keys {sorted(batch)!r}."
            )
        x = batch["input"]
        # Autoencoder: the target IS the observed stack unless the arm supplies a
        # separate (e.g. denoised) reference.
        return PreparedInputs(model_input=x, batch_context={"target": batch.get("target", x)})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        recon, latent = self.env.generator(prepared.model_input)
        return Prediction(output=recon, intermediates=[latent])


__all__ = ["DispersionBlochAEStrategy"]
