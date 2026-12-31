"""Self-Supervised learning via Data Undersampling (SSDU) and Robust SSDU.

SSDU (Yaman et al., MRM 2020) splits the acquired lines into an input set Lambda
and a loss set Theta. Under ``noisier2noise_correction`` it is Robust SSDU
(arXiv:2210.01696): the input is corrupted before the split, the loss covers every
acquired line, and validation applies the Noisier2Noise correction; the estimator
and its derivation live in :mod:`...strategies.robust_ssdu`. The strategy owns the
operator: the network gets ``A^H y~``, its DC gets ``y~``, Lambda and the maps, and
the loss scores ``F S x_hat`` against the multi-coil measurement.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.core.memory_budget_declared import ComputeBudget
from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_kspace_batch
from spectramr.infrastructure.physics.coil_noise_model import injection_coil_factor
from spectramr.infrastructure.physics.multicoil_ei_operator import interleaved_to_complex
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.earlier_scan import EarlierScanMixin
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.rng_streams import (
    strategy_generator,
)
from spectramr.infrastructure.training.strategies.robust_ssdu import (
    context_metric_kspace,
    image_of,
    inject_noisier_kspace,
    split_acquired_mask,
)
from spectramr.infrastructure.training.strategies.ssdu_objective import (
    DEFAULT_SPLIT_OPTIONS,
    check_loss_pairing,
    split_options,
    split_record,
    ssdu_losses,
    ssdu_reconstruct,
    ssdu_split,
)
from spectramr.infrastructure.training.strategies.ssdu_validation import (
    ssdu_validation_forward,
    ssdu_validation_loss,
    ssdu_zero_filled_metrics,
)

from .engine import LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import ValueTerm

logger = logging.getLogger(__name__)

__all__ = ["SSDUReconstructionStrategy", "inject_noisier_kspace", "split_acquired_mask"]


class SSDUReconstructionStrategy(InlineObjectiveMixin, EarlierScanMixin, ReconstructionTrainingStrategy):
    """Reference-free reconstruction via SSDU k-space self-supervision."""

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities,
        paradigm="ssdu",
        workflows=None,
        compute_budget=ComputeBudget(activation_graphs_path="training.ssdu.num_masks"),
    )

    #: Only losses whose name contains "ssdu" are folded; the textual route marker cannot
    #: see that filter, so this flag is what records it (issue #1918).
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = False
    folded_loss_lists: ClassVar[frozenset[str] | None] = frozenset({"kspace_losses"})
    #: The network predicts an image against a k-space target; the mixin's baseline
    #: would grade the k-space input with the arm's asymmetric transform.
    _owns_zero_filled_baseline: ClassVar[bool] = True
    _ZF_BASELINE_METRICS: ClassVar[tuple[str, ...]] = (
        *ReconstructionTrainingStrategy._ZF_BASELINE_METRICS,
        *ReconstructionTrainingStrategy._ZF_OBJECT_METRICS,
    )
    #: ``_measurement`` raises without the batch's mask and measurement.
    validates_on_batch_context: ClassVar[bool] = True
    checkpointed_streams: ClassVar[tuple[str, ...]] = ("_rng",)
    #: Schema default, on the class so an instance built without ``__init__`` reads it.
    score_structural_zeros: bool = False
    split_options: dict[str, Any] = DEFAULT_SPLIT_OPTIONS
    _split_seed: int = 0
    # The validation forward reads y from the context (``_measurement``).
    validation_reads_context_measurement = True

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)
        # Read the typed schema's fields directly so a missing one raises (pitfall #15).
        cfg = getattr(self.config.training, "ssdu", None) if self.config.training else None
        if cfg is None:
            raise ValueError(
                "SSDUReconstructionStrategy requires a training.ssdu block; the split "
                "fraction, seed and the Robust SSDU knobs have no defaults to fall back to."
            )
        self.theta_fraction = float(cfg.theta_fraction)
        self.num_masks = int(cfg.num_masks)
        check_loss_pairing(self.num_masks, getattr(getattr(self, "env", None), "losses", None) or {})
        self.split_options = split_options(cfg, self.config)
        seed = self._split_seed = int(cfg.split_seed)
        self.noisier2noise = bool(cfg.noisier2noise_correction)
        self.noise_std = cfg.noise_std_estimate
        self.noise_model = str(cfg.noise_model)
        self.noise_covariance = str(cfg.noise_covariance)
        self._coil_factor = injection_coil_factor(self.noise_covariance)
        self.noise_std_source = str(cfg.noise_std_source)
        self.n_coils = int(cfg.n_coils)
        self.alpha = float(cfg.alpha)
        self.score_structural_zeros = bool(cfg.score_structural_zeros)
        self._accept_earlier_scan(cfg.earlier_scan)

        # 'robust_ssdu' advertises the Noisier2Noise correction: refuse it with the correction off.
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_key

        if declared_strategy_key(self.config) == "robust_ssdu" and not self.noisier2noise:
            raise ValueError(
                "strategy 'robust_ssdu' requires "
                "ssdu.noisier2noise_correction=true; use 'ssdu' for vanilla SSDU."
            )

        # One stream per rank, carried through the checkpoint (rng_streams).
        self._rng = strategy_generator("strategy_split", "ssdu", seed)
        logger.info(
            "SSDUReconstructionStrategy: theta_fraction=%.3g, num_masks=%d, split_seed=%d, "
            "robust=%s, alpha=%.3g, sigma_source=%s, n_coils=%d, score_structural_zeros=%s",
            *(self.theta_fraction, self.num_masks, seed, self.noisier2noise, self.alpha),
            *(self.noise_std_source, self.n_coils, self.score_structural_zeros),
        )
        logger.info("SSDU split as applied: %s", split_record(self))

    def _snapshot_context(self) -> dict[str, Any]:
        return {**super()._snapshot_context(), "ssdu_split": split_record(self)}

    def _setup_strategy_specific_components(self) -> None:
        # Accept the SSDU mode in addition to the recon-family modes.
        self._verify_strategy_config()
        if self.logging_service:
            self._log_config_features(self.logging_service)

    @classmethod
    def builds_own_model_input_for(cls, config: Any) -> bool:
        """The network is handed ``A^H y``, never the loader's coil channels (#2240)."""
        return True

    @classmethod
    def standalone_infer_blocker(cls, config: object) -> str | None:
        return (
            "SSDU builds A^H y from the batch's mask, measurement and coil maps inside "
            "the training step; infer has no such builder and would feed the file to the "
            "network as is"
        )

    def _measurement(self, context: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """``(y complex [B, C, H, W], acquired mask, complex maps or None)`` off the context."""
        acquired = context.get("mask")
        measured = context.get("measured_kspace")
        if acquired is None or measured is None:
            raise ValueError(
                "SSDU requires batch_context['mask'] and ['measured_kspace'] (the "
                "measurement y); it has no fully-sampled target."
            )
        y = interleaved_to_complex(measured)
        if y.shape[1] != self.n_coils:
            raise ValueError(
                f"ssdu.n_coils={self.n_coils} but the measurement carries {y.shape[1]} coils."
            )
        maps = context.get("coil_sensitivities")
        if maps is not None and not torch.is_complex(maps):
            raise ValueError("SSDU's operator needs COMPLEX coil maps (`sensitivity_complex`).")
        if maps is None and y.shape[1] > 1:
            raise ValueError(
                f"{y.shape[1]}-coil SSDU needs complex coil maps to form A = M F S: "
                "declare the `espirit_sensitivity` transform."
            )
        return y, acquired, maps

    def _network(
        self,
        context: dict[str, Any],
        kspace: torch.Tensor,
        mask: torch.Tensor,
        maps: torch.Tensor | None,
        *,
        validation: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any]]:
        """``(A^H k, forward kwargs, context)`` with DC anchored to ``k`` on ``mask``."""
        bc = {**context, "measured_kspace": kspace, "mask": mask, "coil_sensitivities": maps}
        bc.update(use_dc=False, kspace_adjoint_applied=True)
        lr_image, forward_kwargs = super()._prepare_generator_inputs(
            bc, image_of(kspace, maps, mask), validation=validation
        )
        return lr_image, forward_kwargs, bc

    def _ssdu_weights(self) -> dict[str, float]:
        """Declared loss weights as set up (the names; the step reads the live weight)."""
        weights = getattr(self, "_ssdu_weights_cache", None)
        if weights is None:
            weights = self._ssdu_weights_cache = declared_loss_weights(self.config)
        return weights

    def declared_metric_keys(self) -> frozenset[str]:
        """The ``loss_<name>`` components the step stamps, so the CSV header has their columns."""
        return frozenset(f"loss_{name}" for name in self._ssdu_weights() if "ssdu" in name)

    def _sigma(
        self, y: torch.Tensor, maps: torch.Tensor | None, acquired: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``sigma_n``: declared, or fitted per slice from the coil null space."""
        if self.noise_std_source == "self_calibrated":
            # Undersampled measurement: fit on the ACS band, corrected by its sampled
            # fraction (PAPER.md 6.3); one value per slice, broadcast over coils and pixels.
            sigma = sigma_from_kspace_batch(y, maps, support_policy="acs", acquired=acquired)
            return sigma.view(-1, *([1] * (y.dim() - 1)))
        return torch.as_tensor(float(self.noise_std), dtype=y.real.dtype, device=y.device)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """Every built ``*ssdu*`` loss at its live weight, which is also what its column logs."""

        def term(name: str, loss: Any) -> LossTerm:
            return ValueTerm(
                name,
                lambda ctx: loss(
                    ctx.graded.pred,
                    ctx.graded.target,
                    ctx.prepared.batch_context["ssdu_split"].loss_context,
                ),
            )

        return tuple(term(name, loss) for name, loss in ssdu_losses(self).items())

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        context = self._training_context(step.input_batch, step.target_batch, **step.extras)
        split = ssdu_split(self, context, self._rng, step.extras.get("batch"))
        return PreparedInputs(
            split.source,
            batch_context={"target": step.target_batch, "context": context, "ssdu_split": split},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        context, split = prepared.batch_context["context"], prepared.batch_context["ssdu_split"]
        return Prediction(ssdu_reconstruct(self, context, split, declare_input=True))

    def _validation_loss(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        prediction: torch.Tensor,
        batch_context: dict[str, Any],
        batch_data: Any,
    ) -> torch.Tensor:
        """The training objective on the validation measurement, a held-out split of Omega."""
        return ssdu_validation_loss(self, target_batch, batch_context, batch_data)

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validate on the batch's own measurement, mask and maps, then add ``val_zf_*``.

        The mixin's bare context carried no mask and no measurement, so data
        consistency was silently off at validation (#2327).
        """
        context = kwargs.pop("batch_context", None)
        if context is None:
            context = self.validation_batch_context(input_batch, target_batch, batch_data)
        metrics = super().validation_step(
            input_batch, target_batch, batch_data=batch_data, batch_context=context, **kwargs
        )
        if metrics and context is not None:
            metrics.update(ssdu_zero_filled_metrics(self, context, target_batch, batch_data))
        return metrics

    def _context_metric_prediction(self, raw: torch.Tensor, batch_context: dict[str, Any]):
        return context_metric_kspace(raw, self._measurement(batch_context)[2]), "kspace"

    def _validation_forward(
        self, input_batch: torch.Tensor, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        r"""``f(A^H y)`` with DC on the acquired lines, Noisier2Noise-corrected on
        :math:`\Omega` under Robust SSDU (Eq. 36) and brought back to an image."""
        return ssdu_validation_forward(self, input_batch, batch_context, **kwargs)
