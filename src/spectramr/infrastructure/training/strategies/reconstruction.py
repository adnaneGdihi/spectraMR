"""Reconstruction Training Strategy Module

This module contains Reconstruction training strategies.
"""

# [FORENSIC FIX] - Multislice handling now uses explicit config flag instead of shape heuristics
# to avoid ambiguous channel interpretation. See test_reconstruction_ambiguity.py for validation.

import logging
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import torch.nn as nn

from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.core.metrics.sample_scores import KnownSampleMean
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    PostModelContext,
    apply_post_model,
)
from spectramr.infrastructure.physics.dc_settings import resolve_effective_dc
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.physics.nufft import dispatch as nufft_dispatch
from spectramr.infrastructure.physics.pinn import PINNModule
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.kspace_line_saliency_recorder import attached_recorder
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategy_helpers import (
    StrategyInitializationHelper,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.generators.classical_recon_arrays import (
    arrays_to_collect,
    solver_arrays,
    target_map_stack,
)
from spectramr.models.losses.computers import UnifiedReconstructionLossComputer
from spectramr.models.losses.weights import canonical_loss_name

from ..utils.fitted_map_views import fitted_map_views
from ..utils.support_metrics import known_sample_means
from ..utils.training_utils import clamp_to_range, output_range_enforced
from .equivariant_imaging_metrics import aligned_validation_context
from .generator_artifact_hooks import (
    auxiliary_loss_keys,
    corrupted_input_metrics,
    fold_auxiliary_losses,
)
from .loss_folding import declared_loss_weights, drop_inline, fold_skip_set, scheduled_overrides
from .loss_folding_apply import fold_builder_image_losses
from .mixins.contrast_forwarding import (
    AcquisitionLookup,
    align_contrast_rows,
    aux_map_loss_context,
    bloch_loss_context,
    contrast_inputs,
    declared_acquisition_lookup,
)
from .mixins.reconstruction import AUX_KEY_MAPPING, _as_aux_mapping
from .mixins.solve_report import SolveReportMixin
from .mixins.utils import _callable_accepts_kwarg, _names_parameter, pick_present
from .mixins.validation_objective import UNEVALUATED_AT_VALIDATION
from .tall_locality import add_tall_locality, arm_tall_locality, tall_locality_term

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


from .base import BaseTrainingStrategy
from .mixins.model_validation import ModelValidationMixin
from .mixins.reconstruction import ReconstructionMixin


class ReconstructionStepMixin:
    """The supervised reconstruction step, shared by every strategy that trains on an
    ``(input, target)`` pair through the generator.

    Holds the forward path (batch context, k-space bridge, depth fold, coil maps), the
    loss computation and the validation seams. Base-less, so a strategy composes it at
    the same inheritance depth as :class:`ReconstructionTrainingStrategy`; policy
    attributes (``capabilities``, ``parallel_compat``, loss ownership) belong to each
    concrete strategy; the mixin's own ``parallel_compat`` records what its calls were
    audited for.
    """

    # Its forward path calls _apply_input_conditioning, so the conditioner is built here.
    consumes_input_conditioning = True
    # _generate_predictions applies the post_model chain to the generator output.
    applies_post_model: ClassVar[bool] = True

    # parallel_compat: the backends the step's own generator calls
    # (forward_with_intermediates) were audited for; each strategy still declares its permission.
    parallel_compat = frozenset({"replicated", "sharded"})

    #: The prediction seam is read by derived strategies within one step; validation must not move it.
    validation_restored_state: ClassVar[tuple[str, ...]] = ("_last_prediction", "_last_target")

    #: The k-space -> image bridge decision, resolved on first use and cached:
    #: `needs_kspace_to_image_bridge` reads the registry and the config, neither of
    #: which moves inside a run. Declared on the CLASS, not in `__init__`, because
    #: derived strategies and the validation harnesses build instances that never
    #: run it -- an `__init__`-only attribute turns every such path into an
    #: AttributeError on the forward seam.
    _kspace_bridge: bool | None = None
    _kspace_bridge_checked: bool = False
    _model_accepts_complex: bool | None = None

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        device: torch.device | None = None,
        **kwargs: object,
    ) -> None:
        """Initialize the reconstruction training strategy.

        Args:
            env: The training environment.
            device: Optional torch device.
            **kwargs: Additional args.
        """
        super().__init__(env=env, device=device, **kwargs)

        # Prediction seam (see _compute_losses_impl): the most recent grad-carrying
        # generator output and its loss target, exposed for derived strategies.
        self._last_prediction: torch.Tensor | None = None
        self._last_target: torch.Tensor | None = None

        # Initialize strategy-specific components using unified loss computer
        self.loss_computer = UnifiedReconstructionLossComputer(
            config=self.config,
            device=self.device,
        )

        # Try to load metrics adapter for advanced metrics reporting
        try:
            from spectramr.models.trellis.trellis_metrics_adapter import (
                TrellisMetricsAdapter,
            )

            StrategyInitializationHelper.initialize_metrics_adapter(self, TrellisMetricsAdapter)
        except ImportError:  # pragma: no cover - adapter optional
            pass

        # Initialize data consistency layer for physics-aware reconstruction
        physics_config = self.config.physics if hasattr(self.config, "physics") else None
        dc_config = (
            physics_config.data_consistency
            if physics_config and hasattr(physics_config, "data_consistency")
            else None
        )

        # method "none" means off; the one resolver owns that reading.
        use_dc = bool(dc_config is not None and resolve_effective_dc(self.config).enabled)
        dc_weight = dc_config.weight if dc_config and hasattr(dc_config, "weight") else 1.0
        dc_method = (
            dc_config.method
            if dc_config and hasattr(dc_config, "method")
            else "hard"
        )

        StrategyInitializationHelper.initialize_data_consistency(
            self, use_dc=use_dc, dc_weight=dc_weight, dc_method=dc_method
        )

        self.pinn_module = self._build_pinn_module()

        self._setup_strategy_specific_components()

    def _build_pinn_module(self) -> PINNModule | None:
        """The unweighted PDE-residual module; the weight table applies the ``pinn`` weight once."""
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.infrastructure.physics.pinn import get_pde

        physics = getattr(self.config, "physics", None)
        pinn_config = getattr(physics, "pinn", None)
        enabled = bool(pinn_config is not None and pinn_config.enabled)
        declared = declared_loss_weights(self.config).get("pinn")
        if not enabled:
            if declared:
                raise ConfigurationError(
                    f"losses declares a pinn term at weight {declared} but physics.pinn.enabled "
                    "is not true, so no PDE residual is computed. Enable it or drop the entry."
                )
            return None
        if "lambda_pde" in pinn_config.model_fields_set:
            raise ConfigurationError(
                "physics.pinn.lambda_pde is no longer read: the PINN term is weighted once, by "
                "the loss-weight table. Replace it with a `{name: pinn, weight: <w>}` entry in "
                "losses.image_losses."
            )
        if "boundary_condition" in pinn_config.model_fields_set:
            raise ConfigurationError(
                "physics.pinn.boundary_condition is read by no PDE in infrastructure/physics/"
                "pinn.py; remove it rather than declare a condition that is not applied."
            )
        if declared is None:
            raise ConfigurationError(
                "physics.pinn.enabled is true but no loss list declares the pinn term's weight. "
                "Add `{name: pinn, weight: <w>}` to losses.image_losses."
            )
        return PINNModule(get_pde(pinn_config.pde_type), weight=1.0).to(self.device)

    def declared_metric_keys(self) -> frozenset[str]:
        """``nig_epistemic_var``, which every evidential_unet step stamps (#1682)."""
        parent = getattr(super(), "declared_metric_keys", None)
        keys = set(parent() if callable(parent) else ())
        if self.config.model.model_type == "evidential_unet":
            keys.add("nig_epistemic_var")
        keys |= auxiliary_loss_keys(getattr(self.env, "generator", None) if self.env else None)
        return frozenset(keys)

    def _setup_strategy_specific_components(self) -> None:
        """Initialize reconstruction-specific components and perform
        validation."""
        # Accept reconstruction and derived strategy modes
        self._verify_strategy_config()
        self._refuse_inert_diffusion_knobs()
        if self.logging_service:
            self._log_config_features(self.logging_service)

    def _refuse_inert_diffusion_knobs(self) -> None:
        """Refuse diffusion-only knobs that this strategy never reads."""
        training = getattr(self.config, "training", None)
        if training is None:
            return
        inert = []
        if "diffusion" in training.model_fields_set:
            inert.append("training.diffusion")
        if "num_timesteps" in (training.model_extra or {}):
            inert.append("training.num_timesteps")
        if inert:
            raise ValueError(
                f"{', '.join(inert)} is set but ReconstructionTrainingStrategy never reads it; "
                "remove it or route the arm to a diffusion strategy."
            )

    # _is_implicit_model and _generate_coordinate_grid handled by ReconstructionMixin

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute reconstruction losses for the training step.

        This method orchestrates the reconstruction training process:
        1.  **Preparation:** Extracts context (mask, sensitivity maps) from the batch.
        2.  **Forward Pass:** Generates reconstruction from the model.
        3.  **Physics Consistency:** Applies data consistency (DC) layers if enabled.
        4.  **Loss Computation:** Calculates L1, Perceptual, Frequency, and PINN losses.

        Args:
            input_batch: The input tensor (e.g., undersampled k-space).
            target_batch: The target tensor (e.g., fully-sampled image).
            epoch: Current epoch index.
            **kwargs: Additional batch context (e.g., `mask`, `sensitivity_maps`).

        Returns:
            A dictionary of computed losses, including `g_total_loss`.
        """
        # Extract batch context (CC=2)
        batch_context = self._prepare_batch_context(input_batch, target_batch, **kwargs)

        # Prepare input tensors and forward kwargs (CC=4)
        lr_image, forward_kwargs = self._prepare_generator_inputs(batch_context, input_batch)

        # TALL locality weight (0.0 unless model_type is tall_sr; validated at config load).
        tall_cfg = self.config.training.tall_sr
        locality_weight = tall_cfg.lambda_locality if tall_cfg is not None else 0.0
        arm_tall_locality(cast(nn.Module, self.env.generator), locality_weight)

        # Generate predictions with intermediates (CC=3)
        hr_fakes, intermediate_outputs = self._generate_predictions(
            lr_image, forward_kwargs, batch_context
        )
        # Read the TALL traversal now: any later generator call overwrites it.
        locality = tall_locality_term(cast(nn.Module, self.env.generator), locality_weight)

        # Apply physics constraints and compute specialized losses (CC=5)

        # Compute PINN loss if enabled and module is available
        pinn_loss = None
        if self.pinn_module is not None:
            try:
                pinn_loss = self.pinn_module(hr_fakes, batch_context)
                if isinstance(pinn_loss, torch.Tensor) and pinn_loss.requires_grad:
                    # Guard the .item() (a GPU sync) behind the DEBUG level check
                    # so it does NOT run every step at INFO/WARNING — the f-string
                    # argument is otherwise evaluated before log_debug filters it.
                    # backlog_wasted_compute_audit_2026_05_29 TRAIN-9.
                    if self.logging_service and self.logging_service.logger.isEnabledFor(
                        logging.DEBUG
                    ):
                        self.logging_service.log_debug(
                            f"PINN loss computed: {pinn_loss.item():.6f}"
                        )
            except Exception as e:
                # Do not swallow: an *enabled* pinn_module (self.pinn_module is
                # not None) that errors would otherwise silently drop the PINN
                # constraint from the gradient and train as plain reconstruction
                # (pitfall #9/#10). Surface it loudly.
                if self.logging_service:
                    self.logging_service.log_warning(f"PINN loss computation failed: {e!s}")
                raise

        # Get losses from training environment (built by LossBuilder from config)
        env_losses: dict[str, Any] = {}
        if self.env and hasattr(self.env, "losses"):
            env_losses = self.env.losses or {}
        elif hasattr(self, "context") and self.context and hasattr(self.context, "loss_fn"):
            env_losses = self.context.loss_fn or {}
        # A term the strategy weighs inline (inline_losses) is never handed to the computer too.
        env_losses = drop_inline(env_losses, type(self))

        target = batch_context["hr"]

        eval_fakes, loss_context = self._loss_inputs(hr_fakes, target, batch_context)
        nig_params = loss_context.get("nig_params")

        # Dynamic loss-schedule overrides are published to ``self.loss_computer``
        # by the paradigm-agnostic ``BaseTrainingStrategy.sync_scheduled_loss_weights``
        # (called by the training loop each step) -- no per-strategy copy needed.
        # Thread the live ``iteration`` (supplied by the trainer via train_step ->
        # g_closure -> kwargs) so the spatial-loss warm-up gate advances; dropping it
        # froze those terms at 0 for the whole run (pitfall #16).
        iteration = int(kwargs.get("iteration", 0) or 0)

        loss_output = self.loss_computer.compute(
            pred=eval_fakes,
            target=target,
            epoch=epoch,
            iteration=iteration,
            losses_dict=env_losses,
            pinn_loss=pinn_loss,
            intermediate_outputs=intermediate_outputs,
            **loss_context,
        )

        total_loss = loss_output.total
        components = loss_output.components

        # Build result dict from computed losses
        self._loss_dict_reuse.clear()
        total_loss = add_tall_locality(total_loss, self._loss_dict_reuse, locality)
        total_loss = fold_auxiliary_losses(self.env.generator, total_loss, self._loss_dict_reuse)
        self._loss_dict_reuse["g_total_loss"] = total_loss
        self._loss_dict_reuse.update(components)
        if nig_params is not None:
            # Epistemic variance beta / (nu (alpha - 1)), on device and detached.
            nu, alpha, beta = nig_params[:, 1:2], nig_params[:, 2:3], nig_params[:, 3:4]
            self._loss_dict_reuse["nig_epistemic_var"] = (
                (beta / (nu * (alpha - 1.0)).clamp(min=1e-6)).mean().detach()
            )

        # Ensure 'loss' exists (alias for g_total_loss)
        if "loss" not in self._loss_dict_reuse:
            self._loss_dict_reuse["loss"] = total_loss

        # Compute training metrics (PSNR, SSIM, MAE) for monitoring. Use the live
        # loop iteration (already resolved above) — ``self.env.step`` is frozen at
        # 0, so it would defeat the train_metric_interval throttle and recompute
        # SSIM/PSNR/MAE every step (pitfall #16).
        train_metrics = self._compute_training_metrics(
            pred=eval_fakes,
            target=target_batch,
            config=self.config,
            current_step=iteration,
            batch_data=kwargs.get("batch"),
        )
        # Convert metrics to tensor for consistent return type
        for k, v in train_metrics.items():
            self._loss_dict_reuse[k] = torch.tensor(v, device=self.device)

        # Prediction seam for subclasses (e.g. SyntheticPathologyAugStrategy) that
        # need the grad-carrying generator output to compute region-weighted losses.
        # The model prediction is never written back into the passed batch dict, so
        # subclasses read it from here instead of a nonexistent batch["prediction"]
        # key. We deliberately expose the *grad-carrying* eval_fakes (NOT detached)
        # and the loss target so derived strategies can fold an extra term into
        # g_total_loss that still backprops to the generator.
        self._last_prediction = eval_fakes
        self._last_target = target

        return self._loss_dict_reuse

    def _loss_inputs(
        self, hr_fakes: torch.Tensor, target: torch.Tensor, batch_context: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """The prediction the declared losses grade and the kwargs they read: one owner for training and validation.

        Evidential UNets output 4 parameters (gamma, nu, alpha, beta); structural losses
        see the mean and the full NIG tensor rides as ``nig_params``. Coil maps and the
        loss mask travel as loss kwargs, which ``_call_safe_loss`` filters by signature.
        """
        nig_params = None
        if (
            self.config.model.model_type == "evidential_unet"
            and hr_fakes.shape[1] > target.shape[1]
        ):
            eval_fakes = hr_fakes[:, : target.shape[1]]
            nig_params = hr_fakes
        else:
            eval_fakes = hr_fakes
        loss_context: dict[str, Any] = {}
        if batch_context.get("coil_sensitivities") is not None:
            loss_context["coil_sensitivities"] = batch_context["coil_sensitivities"]
        if batch_context.get("loss_mask") is not None:
            loss_context["loss_mask"] = batch_context["loss_mask"]
        if batch_context.get("group_index") is not None:
            loss_context["group_index"] = batch_context["group_index"]
        if nig_params is not None:
            loss_context["nig_params"] = nig_params
        loss_context.update(bloch_loss_context(unwrap_model(self.env.generator)))
        loss_context.update(aux_map_loss_context(unwrap_model(self.env.generator), batch_context))
        return eval_fakes, loss_context

    def _validation_loss(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        prediction: torch.Tensor,
        batch_context: dict[str, Any],
        batch_data: Any,
    ) -> torch.Tensor | KnownSampleMean:
        """The declared losses on the prediction in hand, as ``_compute_losses_impl`` scores them.

        Covers a class that keeps this mixin's training step; one that overrides it
        computes its own objective, so ``NotImplemented`` sends it to its own step.
        """
        if type(self)._compute_losses_impl is not ReconstructionStepMixin._compute_losses_impl:
            return NotImplemented
        context = dict(batch_context)
        raw = _as_aux_mapping(batch_data) if batch_data is not None else {}
        loss_mask = raw.get("loss_mask") if isinstance(raw, dict) else None
        if isinstance(loss_mask, dict):
            loss_mask = loss_mask.get("data")
        if isinstance(loss_mask, torch.Tensor):
            context["loss_mask"] = loss_mask.to(prediction.device)
        if isinstance(raw.get("group_index"), torch.Tensor):
            context["group_index"] = raw["group_index"]
        # The training context's spellings and order (complex maps first), so a
        # coil-map term scores validation on the maps it trained on.
        if context.get("coil_sensitivities") is None:
            maps = pick_present(*(raw.get(k) for k in AUX_KEY_MAPPING["coil_sensitivities"]))
            if isinstance(maps, dict):
                maps = maps.get("data")
            if isinstance(maps, torch.Tensor):
                context["coil_sensitivities"] = maps.to(prediction.device, non_blocking=True)
        if self._fits_maps():
            totals = [
                prediction.new_full((), float("nan"))
                if pair is None
                else self._scored_objective(*pair, context)
                for pair in self._map_views(prediction, target_batch).valid_pairs()
            ]
            column = torch.stack(totals).double()[:, None]
            return known_sample_means(["val_loss"], column)["val_loss"]
        if self._solves_from_acquisition():
            # An image solver over a k-space loader: grade the pair the metrics grade.
            prediction, target_batch = self._apply_metric_transforms(
                prediction, target_batch, self.config.validation, batch_data=batch_data
            )
        return self._scored_objective(prediction, target_batch, context)

    def _scored_objective(
        self, prediction: torch.Tensor, target_batch: torch.Tensor, context: dict[str, Any]
    ) -> torch.Tensor:
        """The declared losses on one scored pair."""
        eval_fakes, loss_context = self._loss_inputs(prediction, target_batch, context)
        pinn_loss = self.pinn_module(prediction, context) if self.pinn_module is not None else None
        env_losses = {
            n: m
            for n, m in (getattr(self.env, "losses", None) or {}).items()
            if canonical_loss_name(n) not in UNEVALUATED_AT_VALIDATION
        }
        return self.loss_computer.compute(
            pred=eval_fakes,
            target=target_batch,
            epoch=self.loop_state.epoch,
            iteration=resolve_loop_iteration(self),
            losses_dict=env_losses,
            pinn_loss=pinn_loss,
            **loss_context,
        ).total

    def _apply_builder_image_losses(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        components: dict[str, torch.Tensor],
    ) -> torch.Tensor | None:
        """Fold the builder-composed declarative image losses onto an inline total.

        This is the loss-SSOT seam for strategies that override
        :meth:`_compute_losses_impl` and compute their objective inline — for those
        the declarative ``losses:`` block would otherwise be an inert decoy (pitfall
        #16). Delegates the fold to :func:`loss_folding_apply.fold_builder_image_losses`
        (the SSOT), passing the ``loss_schedule`` curriculum overrides
        (``loop_state.loss_weight_overrides``) so a ramp on hfen/lpips actually
        modulates the folded term. Returns ``None`` when no builder losses are
        configured, so inline-only arms stay byte-identical.
        """
        env = getattr(self, "env", None)
        env_losses = (getattr(env, "losses", None) or {}) if env is not None else {}
        if not env_losses:
            return None
        return fold_builder_image_losses(
            env_losses,
            self._weight_table,
            scheduled_overrides(self),
            pred,
            target,
            components,
            inline_managed=self._inline_skip_set(),
            iteration=resolve_loop_iteration(self),
        )

    def _inline_skip_set(self) -> frozenset[str]:
        """The names the fold skips: the strategy's ``inline_losses`` declaration."""
        return fold_skip_set(type(self))

    def _declared_inline_l1_weight(self) -> float:
        """The weight of the inline L1 term, from the loss-weight table (one owner).

        Fourteen field strategies read ``training.<mode>.lambda_l1`` for the same
        number while ``losses.image_losses`` documented another (16 arms said 10.0
        and ran 1.0); the table -- an author-written ``losses.<section>.lambda_l1``
        first, else the ``image_losses`` entry -- is what every other path uses.
        An arm that declares no ``l1`` entry cannot weight a term it never named.
        """
        weight = declared_loss_weights(self.config).get("l1")
        if weight is None:
            raise ValueError(
                f"{type(self).__name__} computes an inline L1 term whose weight lives on "
                "losses.image_losses: declare `- {name: l1, weight: <w>}` there "
                "(training.<mode>.lambda_l1 was retired, mrixfields review 2026-09-03)."
            )
        return float(weight)

    # The batch context is assembled by ReconstructionMixin; generator input
    # preparation is owned here (``_prepare_generator_inputs``), not by the mixin.

    def _prepare_batch_context(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Delegate to ReconstructionMixin, then lift the loss-only keys it does not map.

        ``loss_mask`` (the CoNEX second-repetition lines, emitted by
        ``complementary_rep_masking``) is read by a loss and never by the model,
        so it is carried here rather than in the mixin's model-kwarg table.
        """
        context = self._prepare_batch_context_reconstruction(input_batch, target_batch, **kwargs)
        raw = _as_aux_mapping(kwargs.get("batch", {}))
        loss_mask = raw.get("loss_mask") if isinstance(raw, dict) else None
        if isinstance(loss_mask, dict):
            loss_mask = loss_mask.get("data")
        if isinstance(loss_mask, torch.Tensor):
            context["loss_mask"] = loss_mask.to(input_batch.device, non_blocking=True)
        # Left on the loader's device: group_dro range-checks it on the host for free.
        if isinstance(raw.get("group_index"), torch.Tensor):
            context["group_index"] = raw["group_index"]
        return context

    def validation_batch_context(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any,
    ) -> dict[str, Any] | None:
        """The context ``_validation_forward`` runs on, or ``None`` for the bare default.

        ``validation_step`` and the loop's image capture both call this, so the
        rendered prediction is the one the metrics graded (#2431).
        """
        if batch_data is None or not (
            self.validates_on_batch_context or self._forward_reads_batch_context()
        ):
            return None
        return aligned_validation_context(
            self._prepare_batch_context(input_batch, target_batch, batch=batch_data),
            input_batch,
        )

    def _owns_dc_layer(self) -> bool:
        """The generator carries a data-consistency layer, which reads the batch's measurement."""
        return getattr(self, "dc_layer", None) is not None

    def _solves_from_acquisition(self) -> bool:
        """The generator declares ``reads_acquisition``: a solver reading the mask and coil maps."""
        generator = getattr(getattr(self, "env", None), "generator", None)
        return getattr(type(unwrap_model(generator)), "reads_acquisition", False) is True

    def _fits_maps(self) -> bool:
        """The generator is a voxelwise fit: its maps hold NaN where it failed."""
        generator = getattr(getattr(self, "env", None), "generator", None)
        return getattr(unwrap_model(generator), "returns_maps", False) is True

    def _no_identity_baseline(self) -> str | None:
        """A series with as many images as there are maps has their shape, not their meaning."""
        return "a fit's input is an image series, not a map" if self._fits_maps() else None

    def _metric_transform_views(
        self, pred: torch.Tensor, target: torch.Tensor, metrics_config: Any, **kwargs: Any
    ) -> Any:
        """Fitted maps are in physical units already, so no transform: score their valid voxels."""
        if self._fits_maps():
            return self._map_views(pred, target)
        return super()._metric_transform_views(pred, target, metrics_config, **kwargs)

    def _map_views(self, pred: torch.Tensor, target: torch.Tensor) -> Any:
        return fitted_map_views(pred, target, self.config.data.quantitative.target_maps)

    def _forward_reads_batch_context(self) -> bool:
        return self._owns_dc_layer() or self._solves_from_acquisition()

    def _needs_kspace_adjoint(self, batch_context: dict[str, Any]) -> bool:
        r"""Must this batch be ``ifft2c``'d before the network sees it?

        The adjoint :math:`A^H` and data consistency are two different questions,
        and until #2233 they shared one answer: the ``ifft2c`` below ran ``if
        use_dc``, and ``use_dc`` is ``dc_layer is not None``. A plain U-Net owns
        no DC module, so ``initialize_data_consistency`` cleared the flag — with
        a warning, not a raise — and took the domain bridge down with it. The
        network was then handed raw k-space while the loss, the metrics and the
        previewer all read its output as an image, which renders as the DC-spike
        blob (``ei_unet_m4raw_r4``, cluster run 2026-09-20).

        A strategy that has already applied the adjoint itself — the multi-coil
        EI operator's :meth:`MulticoilEIOperator.prepare` — says so by stamping
        ``kspace_adjoint_applied``, because clearing ``use_dc`` no longer
        suppresses the bridge on its own.
        """
        # A solver takes the loaded form and transforms it itself.
        if batch_context.get("kspace_adjoint_applied") or self._solves_from_acquisition():
            return False
        if self._kspace_bridge is None:
            from spectramr.infrastructure.training.utils.domain_inference import (
                needs_kspace_to_image_bridge,
            )

            self._kspace_bridge = needs_kspace_to_image_bridge(self.config)
            if self._kspace_bridge:
                logger.info(
                    "[DomainBridge] %s consumes the image domain over a k-space "
                    "loader: applying ifft2c to the model input (A^H y).",
                    self.config.model.model_type,
                )
        return self._kspace_bridge

    def _match_declared_input_layout(self, image: torch.Tensor) -> torch.Tensor:
        """Hand the network the complex layout it registered for.

        ``ifft2c`` always returns complex, and a real-valued backbone cannot
        consume that — ``standard_unet`` declares ``accepts_complex=False`` and
        ``in_channels: 2``, i.e. one coil as ``(real, imag)``. Interleaved per
        coil rather than ``cat([real, imag])``: the two differ from two coils up.

        Reuses ``attention_domains.complex_to_interleaved`` rather than adding a
        second one (non-negotiable 17). That function's contract is 4-D; on 5-D
        it interleaves a different axis than a volumetric caller would want, so
        the rank is checked here instead of assumed.
        """
        if not torch.is_complex(image):
            return image
        if self._model_accepts_complex is None:
            from spectramr.models.registry import get_model_capabilities

            caps = get_model_capabilities(str(self.config.model.model_type))
            self._model_accepts_complex = bool(getattr(caps, "accepts_complex", False) or False)
        if self._model_accepts_complex:
            return image
        if image.ndim != 4:
            raise ValueError(
                "[DomainBridge] the k-space adjoint returned a "
                f"{image.ndim}-D tensor; complex_to_interleaved's contract is "
                "[B, C, H, W]. A volumetric arm needs its own layout step rather "
                "than this one applied to the wrong axis."
            )
        from spectramr.models.blocks.attention_domains import complex_to_interleaved

        return complex_to_interleaved(image)

    def _verify_kspace_bridge_once(self, kspace: torch.Tensor) -> None:
        """Confirm the declared bridge against the first batch, then never again.

        ``looks_like_kspace`` needs a host sync, which is forbidden in the loop
        (non-negotiable 9) — so this runs on **one** batch and caches. It raises
        rather than vetoing: a config that declares a k-space loader while the
        loader serves images would otherwise train on a silently IFFT'd image
        and report success (pitfall #9).
        """
        if self._kspace_bridge_checked:
            return
        self._kspace_bridge_checked = True
        from spectramr.infrastructure.training.utils.domain_inference import (
            looks_like_kspace,
        )

        probe = kspace.detach()
        if looks_like_kspace(probe.abs()):
            return
        raise ValueError(
            "[DomainBridge] The config declares a k-space loader feeding an "
            f"image-domain model ({self.config.model.model_type}), so the "
            "strategy is about to apply ifft2c to the model input — but the "
            f"tensor it received (shape={tuple(probe.shape)}) carries no "
            "k-space DC signature, i.e. it is already an image. IFFT-ing it "
            "would train the model on a Hermitian-symmetric 'doubled brain'. "
            "Fix data.dataset_type / data.coils.processing_mode, or the "
            "model's registered input_domain."
        )

    def _prepare_generator_inputs(
        self,
        batch_context: dict[str, Any],
        input_batch: torch.Tensor,
        *,
        validation: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Prepare input tensors and forward kwargs (CC=4 extracted)."""
        multimodal_inputs = batch_context.get("multimodal_inputs")
        measured_kspace = batch_context.get("measured_kspace")
        # Two questions, two answers (non-negotiable 17): `use_dc` says a data
        # consistency layer exists; `_needs_kspace_adjoint` says the network
        # consumes images over a k-space loader. Either one requires the bridge.
        needs_bridge = self._needs_kspace_adjoint(batch_context)
        use_dc = batch_context["use_dc"] or needs_bridge

        # Handle multimodal inputs
        if multimodal_inputs is not None:
            input_tensors = list(multimodal_inputs.values())
            lr_image = torch.cat(input_tensors, dim=1)
        # NeRF/Implicit models: generate coordinate grid instead of using image
        elif self._is_implicit_model():
            # Get target shape from hr in batch_context or input_batch
            hr = batch_context.get("hr")
            if hr is not None:
                B, C, H, W = hr.shape
            else:
                B, _, H, W = input_batch.shape  # Fallback to input_batch shape

            # Generate coordinate grid [B, 2, H, W]
            lr_image = self._generate_coordinate_grid(B, H, W, input_batch.device)

            if hasattr(self, "logging_service") and self.logging_service:
                self.logging_service.log_debug(
                    f"[NeRF] Generated coordinate grid for implicit model: {lr_image.shape}"
                )
        else:
            lr_image = input_batch

        # Convert k-space to image if needed
        if use_dc and multimodal_inputs is None:
            kspace_for_input = pick_present(measured_kspace, input_batch)
            if needs_bridge and measured_kspace is None and self._input_converted_to_image:
                # The input was already converted, so the adjoint would transform an image.
                # Real-stacked k-space the preparation left untouched still takes the bridge.
                raise ValueError(
                    "[DomainBridge] The image-domain model needs the k-space adjoint, but the batch "
                    "carries no measured_kspace and the model input is already image-domain, so "
                    "ifft2c would transform an image. Publish measured_kspace from the loader or "
                    "declare model.model_domain: kspace."
                )
            trajectory = batch_context.get("trajectory")
            dcf = batch_context.get("dcf")

            if trajectory is not None:
                # Non-Cartesian (B, C, N) samples take the NUFFT adjoint of data.nufft_backend.
                # Collation can add a (B, 1, ...) axis.
                if kspace_for_input.ndim == 4 and kspace_for_input.shape[1] == 1:
                    kspace_for_input = kspace_for_input.squeeze(1)

                if trajectory is not None and trajectory.ndim == 4 and trajectory.shape[1] == 1:
                    trajectory = trajectory.squeeze(1)

                dcf = batch_context.get("dcf")
                if dcf is not None and dcf.ndim == 3 and dcf.shape[1] == 1:
                    dcf = dcf.squeeze(1)

                # kspace: (B, C, N) -> (B, C, N) [OK]
                # traj: (B, N, 2) -> (B, 2, N) [Transpose needed if loaded as (N, 2)]
                # traj: (B, 2, N) [OK]
                if trajectory.ndim == 3 and trajectory.shape[-1] == 2:
                    ktraj = trajectory.transpose(1, 2)  # (B, 2, N)
                else:
                    ktraj = trajectory

                im_size = self._declared_im_size(batch_context)
                if dcf is not None:  # per-item density compensation, (B, 1, N) over the coils
                    kspace_for_input = kspace_for_input * (dcf.unsqueeze(1) if dcf.ndim == 2 else dcf)
                backend = self.config.data.nufft_backend
                lr_image = nufft_dispatch.adjoint(backend, kspace_for_input, ktraj, im_size)
                if getattr(self, "_nufft_applied", None) is None:
                    self._nufft_applied = nufft_dispatch.describe(backend, kspace_for_input.device)

            else:
                # Cartesian
                if needs_bridge:
                    self._verify_kspace_bridge_once(kspace_for_input)
                lr_image = ifft2c(kspace_for_input)
                if needs_bridge:
                    lr_image = self._match_declared_input_layout(lr_image)

        # Track if we reshapped slices (for reshaping auxiliary tensors)
        num_slices = 1
        was_reshaped = False

        # Handle multi-slice k-space data
        # Use explicit config flag instead of shape-based inference
        config = self.config
        model_in_channels = config.model.in_channels if hasattr(config.model, "in_channels") else 2
        multislice_enabled = config.data.multislice_enabled
        is_multislice = (
            multislice_enabled
            and model_in_channels == 2
            and lr_image.ndim == 4
            and lr_image.shape[1] > 2
            and lr_image.shape[1] % 2 == 0
        )

        if is_multislice:
            # Multi-slice k-space data: (B, num_slices*2, H, W)
            # where channels are [slice1_real, slice1_imag, ...]
            # Reshape to (B*num_slices, 2, H, W) for per-slice processing
            B, channels, H, W = lr_image.shape
            num_slices = channels // 2
            was_reshaped = True
            # Reshape: (B, num_slices*2, H, W) -> (B, num_slices, 2, H, W)
            # -> (B*num_slices, 2, H, W)
            # [PERF] Use contiguous().view() per debugger.md Rule 11
            lr_image = lr_image.contiguous().view(B, num_slices, 2, H, W)
            # [PERF B10] Removed no-op permute(0,1,2,3,4) (identity permutation)
            lr_image = lr_image.contiguous().view(B * num_slices, 2, H, W)
            if hasattr(self, "logging_service") and self.logging_service:
                self.logging_service.log_debug(
                    f"Multi-slice reshape: input (B={B}, channels={channels}, "
                    f"H={H}, W={W}) -> output (B={B * num_slices}, 2, {H}, {W}), "
                    f"num_slices={num_slices}"
                )
        # Handle complex k-space data: (B, num_slices, H, W) complex
        # -> (B*num_slices, 2, H, W) real/imag
        elif model_in_channels == 2 and torch.is_complex(lr_image) and lr_image.ndim == 4:
            # (B, num_slices, H, W) complex -> (B, num_slices, H, W, 2)
            real_imag = torch.view_as_real(lr_image)
            B, num_slices_complex, H, W, _ = real_imag.shape
            num_slices = num_slices_complex
            was_reshaped = True
            # Permute to (B, num_slices, 2, H, W) then reshape
            # [PERF] Use contiguous().view() per debugger.md Rule 11
            real_imag = real_imag.permute(0, 1, 4, 2, 3)  # (B, num_slices, 2, H, W)
            lr_image = real_imag.contiguous().view(B * num_slices, 2, H, W)

        # If we reshaped the main input, also reshape auxiliary tensors to match
        if was_reshaped and num_slices > 1:
            # Reshape measured_kspace if present
            if measured_kspace is not None:
                # measured_kspace shape: (B, C, H, W) or (B, H, W)
                # Only reshape if it can be divided by num_slices
                if measured_kspace.ndim == 4:
                    B_orig, C, H_k, W_k = measured_kspace.shape
                    # Only reshape if C is divisible by num_slices
                    # (accounts for multi-coil data)
                    if C % num_slices == 0:
                        C_per_slice = C // num_slices
                        # (B, C, H, W) -> (B*num_slices, C_per_slice, H, W)
                        # [PERF] Use contiguous().view() per debugger.md Rule 11
                        measured_kspace = measured_kspace.contiguous().view(
                            B_orig, num_slices, C_per_slice, H_k, W_k
                        )
                        # [PERF B10] Removed no-op permute(0,1,2,3,4) (identity permutation)
                        measured_kspace = measured_kspace.contiguous().view(
                            B_orig * num_slices, C_per_slice, H_k, W_k
                        )
                        batch_context["measured_kspace"] = measured_kspace
                    else:
                        pass
                elif measured_kspace.ndim == 3:
                    # (B, H, W) -> (B*num_slices, H, W) by repeating for each slice
                    B_orig, H_k, W_k = measured_kspace.shape
                    measured_kspace = measured_kspace.repeat_interleave(num_slices, dim=0)
                    batch_context["measured_kspace"] = measured_kspace

            # Reshape mask if present
            if batch_context.get("mask") is not None:
                mask = batch_context["mask"]
                # mask shape: (B, H, W) or (B, 1, H, W)
                if mask.ndim == 4 and mask.shape[1] == 1:
                    # (B, 1, H, W) -> (B*num_slices, 1, H, W)
                    # by repeating for each slice
                    B_orig = mask.shape[0]
                    mask = mask.repeat_interleave(num_slices, dim=0)
                    batch_context["mask"] = mask
                elif mask.ndim == 3:
                    # (B, H, W) -> (B*num_slices, H, W) by repeating for each slice
                    B_orig = mask.shape[0]
                    mask = mask.repeat_interleave(num_slices, dim=0)
                    batch_context["mask"] = mask

            # Reshape coil_sensitivities if present
            if batch_context.get("coil_sensitivities") is not None:
                coil_sens = batch_context["coil_sensitivities"]
                # coil_sens shape: (B, C, H, W)
                if coil_sens.ndim == 4:
                    # (B, C, H, W) -> (B*num_slices, C, H, W)
                    # by repeating for each slice
                    B_orig = coil_sens.shape[0]
                    C = coil_sens.shape[1]
                    coil_sens = coil_sens.repeat_interleave(num_slices, dim=0)
                    batch_context["coil_sensitivities"] = coil_sens

            # Reshape hr if present
            if batch_context.get("hr") is not None:
                hr = batch_context["hr"]
                # hr shape: (B, C_hr, H, W)
                if hr.ndim == 4:
                    B_orig, C_hr, H_hr, W_hr = hr.shape
                    if C_hr == num_slices:
                        # Case: HR has 1 channel per slice (e.g. magnitude)
                        # (B, num_slices, H, W) -> (B, num_slices, 1, H, W)
                        # -> (B*num_slices, 1, H, W)
                        hr = hr.unsqueeze(2)  # (B, num_slices, 1, H, W)
                        hr = hr.contiguous().view(B_orig * num_slices, 1, H_hr, W_hr)
                        batch_context["hr"] = hr
                    elif C_hr == num_slices * 2:  # Assuming 2 output channels per slice?
                        # (B, num_slices*2, H, W) -> (B, num_slices, 2, H, W)
                        # -> (B*num_slices, 2, H, W)
                        hr = hr.contiguous().view(B_orig, num_slices, 2, H_hr, W_hr)
                        # [PERF B10] Removed no-op permute(0,1,2,3,4) (identity permutation)
                        hr = hr.contiguous().view(B_orig * num_slices, 2, H_hr, W_hr)
                        batch_context["hr"] = hr

        # Build forward kwargs
        forward_kwargs: dict[str, Any] = {}
        generator = cast(nn.Module, self.env.generator)
        # Signature gating reads the inner module: a DDP/DP wrapper's forward is
        # ``(*args, **kwargs)``, so every kwarg would be injected into every model.
        generator_forward = getattr(unwrap_model(generator), "forward", None)

        if generator_forward is not None:
            if measured_kspace is not None and _callable_accepts_kwarg(
                generator_forward, "kspace_measured"
            ):
                forward_kwargs["kspace_measured"] = batch_context.get(
                    "measured_kspace", measured_kspace
                )
            if batch_context.get("mask") is not None and _callable_accepts_kwarg(
                generator_forward, "mask"
            ):
                forward_kwargs["mask"] = batch_context["mask"]
            if batch_context.get("coil_sensitivities") is not None and _callable_accepts_kwarg(
                generator_forward, "sensitivity_maps"
            ):
                forward_kwargs["sensitivity_maps"] = batch_context["coil_sensitivities"]
            if batch_context.get("trajectory") is not None and _callable_accepts_kwarg(
                generator_forward, "k_trajectory"
            ):
                forward_kwargs["k_trajectory"] = batch_context["trajectory"]

            if self._solves_from_acquisition():
                if batch_context.get("dcf") is not None:
                    forward_kwargs["dcf"] = batch_context["dcf"]
                required = getattr(unwrap_model(generator), "array_names", ())
                if names := arrays_to_collect(required, self.config.data):
                    forward_kwargs["solver_arrays"] = solver_arrays(
                        names, self.config.data, batch_context, input_batch.device
                    )

            # Further repetitions a Noise2Noise pairing hands the model beside its input.
            for key in ("kernel_source", "repetition_pair"):
                if batch_context.get(key) is not None and _callable_accepts_kwarg(
                    generator_forward, key
                ):
                    forward_kwargs[key] = batch_context[key]

            # Inject slice_indices if model requires it (e.g., for MedGS folded Gaussians)
            if batch_context.get("slice_indices") is not None and _callable_accepts_kwarg(
                generator_forward, "slice_indices"
            ):
                forward_kwargs["slice_indices"] = batch_context["slice_indices"]

            # This generic forward is not a diffusion process (time-conditioned
            # subclasses draw their own t), so every split gets the t=0 that every
            # existing checkpoint already saw at validation and predict.
            if _callable_accepts_kwarg(generator_forward, "timesteps"):
                forward_kwargs["timesteps"] = torch.zeros(
                    (lr_image.shape[0],), device=lr_image.device
                )

            # Field-strength conditioning for cross-field renderers
            # (``AnatomyFieldRenderer`` / ``CrossFieldRenderer`` & friends) that
            # take ``field_strength`` as a keyword-only, REQUIRED argument. This is
            # the LIVE seam used by both training (``_compute_losses``) and
            # validation (``_validation_forward`` -> here); the field-aware override
            # in ``xfield_fm_strategy`` re-sets it after ``super()`` so those arms
            # are unaffected. Prefer the TARGET field (render at the requested
            # field) over the source. Signature-gated via ``_callable_accepts_kwarg``
            # so plain models are untouched, and NEVER defaulted — a model that
            # requires ``field_strength`` with no field in the batch still raises,
            # which is the honest signal (pitfall #9). Fixes the mrixfields
            # ``b17_dice_risk_calibration`` crash: a calibration arm inherits this
            # generic validation forward with no field-aware override, so before
            # this injection the renderer raised "missing 1 required keyword-only
            # argument: 'field_strength'" -> zero successful validation batches
            # (CLAUDE.md #10).
            if _names_parameter(generator_forward, "field_strength_target"):
                # A two-field forward (source ``field_strength`` + ``field_strength_target``)
                # reads each field under its own name; the target-first rule below would feed
                # it the target twice (#197).
                for key in ("field_strength", "field_strength_target"):
                    if batch_context.get(key) is not None:
                        forward_kwargs[key] = batch_context[key]
            elif _callable_accepts_kwarg(generator_forward, "field_strength"):
                fs = batch_context.get("field_strength_target", batch_context.get("field_strength"))
                if fs is not None:
                    forward_kwargs["field_strength"] = fs
            if batch_context.get("contrast_id") is not None and _callable_accepts_kwarg(
                generator_forward, "contrast_id"
            ):
                forward_kwargs["contrast_id"] = batch_context["contrast_id"]
            forward_kwargs.update(
                self._contrast_idx_kwargs(
                    generator_forward,
                    pick_present(*(batch_context.get(k) for k in AUX_KEY_MAPPING["contrast_id"])),
                    lr_image.shape[0],
                )
            )

        return lr_image, forward_kwargs

    #: Built on first use from ``data.multi_contrast.acquisition_params`` (#2410).
    _acquisition_lookup: AcquisitionLookup | None = None

    def _contrast_idx_kwargs(
        self, generator_forward: Any, contrast: torch.Tensor | None, rows: int
    ) -> dict[str, Any]:
        """``contrast_idx`` and ``acquisition_params`` for a forward that names them (#2410).

        A bare ``**kwargs`` does not opt in: a backbone alias would pass them on to
        a network that rejects them. ``data.multi_contrast.enabled`` is the switch, so
        an arm with it off trains the same network unconditioned.
        """
        multi_contrast = self.config.data.multi_contrast
        takes_idx, takes_acq = contrast_inputs(generator_forward, multi_contrast)
        if not (takes_idx or takes_acq):
            return {}
        if contrast is None:
            raise ValueError(
                "data.multi_contrast.enabled is true and the generator takes "
                "contrast_idx, but the batch carries no contrast id; the model would "
                "train unconditioned."
            )
        contrast = align_contrast_rows(contrast, rows)
        kwargs: dict[str, Any] = {"contrast_idx": contrast} if takes_idx else {}
        if takes_acq and multi_contrast.acquisition_params:
            if self._acquisition_lookup is None:
                self._acquisition_lookup = declared_acquisition_lookup(multi_contrast)
            kwargs["acquisition_params"] = self._acquisition_lookup(contrast)
        return kwargs

    def _declared_im_size(self, batch_context: dict[str, Any]) -> Any:
        """Image grid for the NUFFT adjoint: the target's, else the generator's, else 256.

        The generator is read through ``unwrap_model``: a DDP/DP wrapper does not
        forward attribute reads, so ``im_size`` would silently fall back to 256.
        """
        hr = batch_context.get("hr")
        if hr is not None:
            return hr.shape[-2:]
        return getattr(unwrap_model(self.env.generator), "im_size", (256, 256))

    def _generate_predictions(
        self,
        lr_image: torch.Tensor,
        forward_kwargs: dict[str, Any],
        batch_context: dict[str, Any],
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Generate predictions with optional intermediates (CC=3 extracted)."""
        generator = cast(nn.Module, self.env.generator)
        # Strategy-level FiLM conditioning (model.conditioning). No-op object
        # passthrough when disabled; modulates lr_image on the configured domain
        # axes (contrast_id / field_strength / scanner_id / site_id) otherwise.
        lr_image = self._apply_input_conditioning(lr_image, batch_context)
        hr_fakes = generator(lr_image, **forward_kwargs)

        # Handle models that return tuples (e.g., DisentangledMRI returns (output, mu, logvar))
        if isinstance(hr_fakes, tuple):
            # First element is the main output, rest are auxiliary outputs (mu, logvar, etc.)
            hr_fakes = hr_fakes[0]

        intermediate_outputs = None
        inner = unwrap_model(generator)
        if hasattr(inner, "forward_with_intermediates") and inner is not generator:
            # Calling the inner method bypasses DDP/DP.forward (no reducer arming, no
            # gradient all-reduce), so it can never run under a wrapper. Deep
            # supervision is refused when configured; otherwise the wrapper's forward
            # output stands, since no loss consumes the intermediates.
            if self.config.losses.lambda_deep_supervision > 0:
                raise RuntimeError(
                    "The generator is wrapped (DistributedDataParallel / DataParallel), "
                    f"which hides forward_with_intermediates from the strategy, but "
                    f"losses.lambda_deep_supervision={self.config.losses.lambda_deep_supervision} "
                    "needs its intermediate outputs. Set losses.lambda_deep_supervision: 0 "
                    "or run without DDP/DP."
                )
        elif hasattr(inner, "forward_with_intermediates"):
            try:
                intermediate_outputs = generator.forward_with_intermediates(
                    lr_image, **forward_kwargs
                )
                hr_fakes = intermediate_outputs[-1]
                # Also handle tuple case for intermediates
                if isinstance(hr_fakes, tuple):
                    hr_fakes = hr_fakes[0]
            except Exception as e:
                # A model that advertises ``forward_with_intermediates`` but
                # errors would otherwise silently lose its deep-supervision loss
                # path and train on the plain forward only (pitfall #10). Log
                # and re-raise so the broken intermediate path is surfaced.
                if self.logging_service:
                    self.logging_service.log_warning(
                        f"Failed to get intermediate outputs from generator: {e}",
                        model_type=self.config.model.model_type,
                    )
                raise

        hr_fakes = apply_post_model(
            self.adapter_chains,
            hr_fakes,
            getattr(self, "_post_model_context", None) or PostModelContext(),
        )

        if output_range_enforced(self.config):
            hr_fakes = clamp_to_range(hr_fakes, enable=True, telemetry=False)

        # [DC CONSOLIDATION] DC is now applied internally by the generator if enabled.
        # This prevents "double DC" application and maintains SSOT in the model layer.
        pass

        return hr_fakes, intermediate_outputs

    def _validation_forward(
        self,
        input_batch: torch.Tensor,
        batch_context: dict[str, Any],
        **kwargs: Any,
    ) -> torch.Tensor:
        """Use ReconstructionMixin to generate validation predictions."""
        lr_image, forward_kwargs = self._prepare_generator_inputs(
            batch_context, input_batch, validation=True
        )
        generator = cast(nn.Module, self.env.generator)
        lr_image = self._apply_input_conditioning(lr_image, batch_context)
        self._offer_forward_kwargs(lr_image, forward_kwargs, batch_context)
        out = self._generator_validation_forward(generator, lr_image, forward_kwargs)
        if isinstance(out, dict) and self._solves_from_acquisition():
            return target_map_stack(out, self.config.data, unwrap_model(generator).meta)
        return out

    def _offer_forward_kwargs(
        self,
        lr_image: torch.Tensor,
        forward_kwargs: dict[str, Any],
        batch_context: dict[str, Any] | None,
    ) -> None:
        """Strategy-specific extra generator kwargs, shared by training and validation."""


class ReconstructionTrainingStrategy(
    ReconstructionStepMixin,
    SolveReportMixin,
    ModelValidationMixin,
    ReconstructionMixin,
    BaseTrainingStrategy,
):
    """Reconstruction training strategy for supervised MRI image reconstruction.

    This strategy implements pure reconstruction-only training without adversarial
    components. It supports multiple loss functions (L1, L2, SSIM, perceptual) and
    optional physics-informed neural network (PINN) constraints for k-space consistency.

    Multislice Support:
    - Uses explicit `data.multislice_enabled` config flag to avoid ambiguous shape heuristics
    - Automatically reshapes multi-slice data from (B, num_slices*2, H, W) to (B*num_slices, 2, H, W)
    - Handles auxiliary tensors (k-space, masks, sensitivities) consistently with slice reshaping

    Typical use cases:
    - Baseline reconstruction models (U-Net, Vision Mamba, Swin Transformer)
    - Transfer learning initialization before adversarial fine-tuning
    - Fast convergence when paired data is available
    - Physics-driven reconstruction with data consistency layers

    Loss Components:
    - **L1**: Mean absolute error (MAE) reconstruction loss
    - **L2**: Mean squared error (MSE) reconstruction loss
    - **SSIM**: Structural similarity index for perceptual quality
    - **Perceptual**: VGG/LPIPS-based perceptual loss
    - **K-space**: Frequency domain reconstruction fidelity
    - **PINN**: Physics-informed constraints (optional)

    Attributes:
        loss_computer: Unified loss computation module handling all reconstruction losses.
        config: Training configuration (read-only).
        device: PyTorch device (CPU or CUDA).

    Config Requirements:
        ```yaml
        training:
          training_mode: reconstruction
        objectives:
          reconstruction:
            lambda_l1: 1.0          # L1 loss weight
            lambda_l2: 0.0          # L2 loss weight (optional)
            lambda_ssim: 0.1        # SSIM loss weight (optional)
            lambda_perceptual: 0.01 # Perceptual loss weight (optional)
        ```

    Raises:
        ValueError: If training_mode is not 'reconstruction'.
        AttributeError: If required config sections are missing.

    Example:
        >>> from spectramr.infrastructure.training.strategies.reconstruction import ReconstructionTrainingStrategy
        >>> from spectramr.infrastructure.training.contexts import TrainingEnvironment
        >>>
        >>> env = TrainingEnvironment(config=TrainingSettings.from_yaml('config.yaml'))
        >>> strategy = ReconstructionTrainingStrategy(env=env)
        >>>
        >>> # Training step
        >>> losses = strategy.train_step(batch, epoch=0, step=100)
        >>> print(losses['g_total_loss'].item())  # Total weighted loss
        >>> print(losses['loss_l1'].item())       # L1 component

    Note:
        This strategy does NOT include:
        - Adversarial losses (use GANTrainingStrategy)
        - VAE KL divergence (use VAETrainingStrategy)
        - Diffusion denoising (use DiffusionTrainingStrategy)
    """

    reports_loss_terms: ClassVar[bool] = True
    inference_family: ClassVar[str | None] = "reconstruction"

    # parallel_compat: a permission is never inherited (strategy_compat), so the
    # strategy declares its own; the FSDP arm is workflow_baselines/b2_structural_recon_m4raw_fsdp.yaml.
    # "pipelined": one optimizer over the generator's forward, no discriminator.
    parallel_compat = frozenset({"replicated", "sharded", "pipelined"})

    # Domain axes this paradigm can populate from the batch (via data.expose_*).
    # Widens ConditioningMixin's empty default so model.conditioning passes the
    # Tier-1 conditioning_sources_supported audit on recon arms. severity_vec is
    # deliberately excluded — it is a virtual-fiducial-only quantity.
    _SUPPORTED_CONDITION_SOURCES = (
        "field_strength",
        "scanner_id",
        "site_id",
        "contrast_id",
    )

    #: Loss ownership (mrixfields review 2026-09-03). The base reconstruction path
    #: computes every declared ``losses.image_losses`` entry through the builder,
    #: except the PDE residual of ``_build_pinn_module``, which is inline. A subclass that overrides
    #: ``_compute_losses_impl`` redeclares both, and ``test_loss_ownership`` pins
    #: ``folds_image_losses`` against the source (a call to
    #: ``super()._compute_losses_impl`` or ``_apply_builder_image_losses``).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"pinn"})
    folds_image_losses: ClassVar[bool | None] = True
    #: Every built entry goes to the loss computer as ``losses_dict``, whatever its list.
    folded_loss_lists: ClassVar[frozenset[str] | None] = frozenset({"image_losses", "kspace_losses", "complex_losses", "latent_losses"})

    #: The base step returns ``loss_computer``'s components verbatim, so the CSV
    #: header declares the computer's stamped keys (``loss_nonfinite_substitutions``
    #: was discarded on every CoNEX step). A subclass that replaces the step does not
    #: forward them unless it says so.
    forwards_loss_components: ClassVar[bool] = True

    #: One deterministic call of ``_validation_forward`` on the loaded measurement and mask.
    #: A subclass that replaces any method of that seam no longer inherits the claim.
    kspace_line_saliency_forward: ClassVar[str] = "single"
    _LINE_SALIENCY_SEAM: ClassVar[tuple[str, ...]] = (
        "validation_step",
        "validation_batch_context",
        "_validation_forward",
        "undersampled_input",
        "_prepare_generator_inputs",
        "_generate_predictions",
        "_generator_validation_forward",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "forwards_loss_components" not in cls.__dict__:
            cls.forwards_loss_components = (
                cls._compute_losses_impl is ReconstructionStepMixin._compute_losses_impl
            )
        if "kspace_line_saliency_forward" not in cls.__dict__:
            same = all(
                getattr(cls, name) is getattr(ReconstructionTrainingStrategy, name)
                for name in cls._LINE_SALIENCY_SEAM
            )
            cls.kspace_line_saliency_forward = "single" if same else "undeclared"

    #: Whether ``_validation_forward`` needs the batch's own measurement, mask and
    #: coil maps. Off, validation keeps the mixin's bare context; on, both the
    #: metric pass and the image capture build it through
    #: :meth:`validation_batch_context`.
    validates_on_batch_context: ClassVar[bool] = False

    #: Workflow tags: structural MRI reconstruction. This is what backs the
    #: ``mri_structural`` regime's LIVE claim in the maturity ledger.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="reconstruction",
        workflows=frozenset({Regime.STRUCTURAL}),
        tasks=frozenset({Task.RECONSTRUCTION}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    # validation_step defers to ModelValidationMixin, which applies post_model.
    applies_post_model: ClassVar[bool] = True

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validate with the batch's contrast id, which the training step already passes.

        The mixin's bare validation context carried no ``contrast_id``, so a
        contrast-conditioned generator (or ``model.conditioning`` on
        ``contrast_id``) trained conditioned and was graded contrast-agnostic.
        Only ``contrast_id`` is lifted; the k-space, mask and coil-map context
        stays behind ``validates_on_batch_context``, except for a generator that
        owns a data-consistency layer: training hands it the measurement and the
        mask, and a bare context would grade it with the layer switched off. A
        generator that declares ``reads_acquisition`` is handed the same context.
        """
        if (
            kwargs.get("batch_context") is None
            and batch_data is not None
            and self._forward_reads_batch_context()
        ):
            kwargs["batch_context"] = self.validation_batch_context(
                input_batch, target_batch, batch_data
            )
        if kwargs.get("batch_context") is None and batch_data is not None:
            contrast = _batch_contrast_id(batch_data, input_batch)
            if contrast is not None:
                kwargs["batch_context"] = {
                    "use_dc": False,
                    "measured_kspace": None,
                    "contrast_id": contrast,
                }
        metrics = super().validation_step(input_batch, target_batch, batch_data=batch_data, **kwargs)
        # Bound by the held-out test pass only; probes lines on the context just scored.
        saliency = attached_recorder(self)
        if saliency is not None and type(self).kspace_line_saliency_forward == "single":
            saliency.observe(
                self, input_batch, target_batch, kwargs.get("batch_context"), batch_data
            )

        def corrupted_pass() -> dict[str, Any]:
            # The held-out test writer renders the clean prediction only.
            writer = getattr(self, "_test_slice_writer", None)
            self._test_slice_writer = None
            try:
                return super(ReconstructionTrainingStrategy, self).validation_step(
                    input_batch, target_batch, batch_data=batch_data, **kwargs
                )
            finally:
                self._test_slice_writer = writer

        generator = getattr(self.env, "generator", None) if self.env else None
        metrics.update(corrupted_input_metrics(generator, metrics, corrupted_pass))
        metrics.update(
            self._validation_witnesses(input_batch, target_batch, kwargs.get("batch_context"))
        )
        return metrics

    def _validation_witnesses(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, batch_context: Any
    ) -> dict[str, float]:
        """A class's extra validation metrics; overriding this keeps validation_step on the DC gate."""
        return {}

    def _snapshot_context(self) -> dict[str, Any]:
        """Stamp the NUFFT the non-Cartesian adjoint applied (backend, and on CUDA its libraries)."""
        extra = super()._snapshot_context()
        if getattr(self, "_nufft_applied", None) is not None:
            extra["nufft"] = self._nufft_applied
        return extra


def _batch_contrast_id(batch_data: Any, input_batch: torch.Tensor) -> torch.Tensor | None:
    """The batch's contrast id under the ``AUX_KEY_MAPPING`` spellings, or ``None``."""
    raw = _as_aux_mapping(batch_data)
    for key in AUX_KEY_MAPPING["contrast_id"]:
        value = raw.get(key)
        if isinstance(value, torch.Tensor):
            if value.shape[0] != input_batch.shape[0]:
                raise ValueError(
                    f"validation batch carries {value.shape[0]} contrast_id value(s) for "
                    f"{input_batch.shape[0]} input rows; refusing to broadcast a contrast "
                    "onto rows it was not recorded for."
                )
            return value.to(input_batch.device, non_blocking=True)
    return None
