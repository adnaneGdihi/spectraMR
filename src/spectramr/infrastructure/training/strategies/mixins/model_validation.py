"""Model Validation Mixin Module.

This module provides a reusable mixin for model validation, handling
batch unpacking, prediction generation, and metric computation.
"""

import functools
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from types import MappingProxyType
from typing import Any, ClassVar

import torch

from spectramr.core.device_backend import oom_exceptions
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    PostModelContext,
    apply_post_model,
    apply_pre_loss_target,
    apply_pre_model,
)
from spectramr.infrastructure.training.utils.training_utils import (
    clamp_to_range,
    output_range_enforced,
)
from spectramr.models.interfaces.bottleneck import scored_reconstruction

from ..validation_chunking import reconstruction_output
from ..validation_rng import fixed_validation_draws
from ..validation_windowing import validation_forward
from .metrics_mixin import validation_prepared_input
from .recorrupted_inference import RecorruptedInference, resolve_recorrupted_inference
from .test_slice_feed import feed_test_slice_writer
from .test_time_refinement import (
    TestTimeRefinement,
    TestTimeSpec,
    resolve_test_time_optimization,
)
from .utils import interleave_complex_channels, pick_present
from .validation_context import SUPPLIED_FIELDS, context_metric_names, fold_depth, unfold_depth
from .validation_context_metrics import compute_context_metrics
from .validation_measurement import project_prediction, simulates_scans, with_measurement
from .validation_noise import metrics_needing_noise_cov, validation_noise_covariance
from .validation_objective import validation_objective
from .validation_support import coil_support_scores

logger = logging.getLogger(__name__)


class ModelValidationMixin(ABC):
    #: Metrics the input-as-prediction baseline is graded on. Intersected with
    #: the arm's configured specs by ``ValidationMetricsComputer.compute(only=)``,
    #: never added to them (one owner of "which metrics does this arm grade on").
    # ssim included: the one-virtual-coil EI pair selects on val_ssim and reads it
    # against the zero-filled adjoint, which needs the same column on the baseline.
    _ZF_BASELINE_METRICS: tuple[str, ...] = ("psnr", "ssim", "hfen")
    #: The object-only pair, added by the strategies whose cohorts read it (EI, SSDU, n2n).
    _ZF_OBJECT_METRICS: tuple[str, ...] = ("robust_mri_psnr", "clinical_ssim")
    #: Reported once per strategy instance when the baseline cannot be formed.
    _zf_baseline_not_applicable_reported: bool = False
    #: A validation forward that draws per sample receives the whole batch as ``batch_data``.
    validation_forward_takes_batch_data: bool = False
    #: The coil-manifold projection announces itself once (pitfall 15's provenance leg).
    _coil_projection_logged: bool = False
    #: ``validation.scoring.recorrupted_inference``, resolved on the first step:
    #: ``False`` until then, ``None`` when the knob is off.
    _recorrupted_inference: RecorruptedInference | TestTimeRefinement | bool | None = False
    _observe_condition: Callable[..., None]  #: of ``ValidationMixin``

    # Overwritten per instance by BaseTrainingStrategy; the empty default keeps bare stubs valid.
    adapter_chains: Any = MappingProxyType({})
    # validation_step applies the post_model chain to the generator output.
    applies_post_model: ClassVar[bool] = True

    @classmethod
    def routes_context_metric(cls, name: str) -> bool:
        """Whether this path hands ``name`` the context it declared it needs.

        Read by the ``context_metrics_routed`` audit check. A strategy with its own
        ``validation_step`` does not inherit this, and a context metric configured on
        one raises there for want of its maps instead of producing a column.
        """
        return set(MetricsRegistry.needs(name)) <= SUPPLIED_FIELDS

    def _scoring_estimator(self, config: Any) -> RecorruptedInference | TestTimeRefinement | None:
        """The estimator the arm declares (at most one), resolved and announced once."""
        if self._recorrupted_inference is False:
            # No validation block declares no knob, as for coil_manifold_projection.
            declared = config is not None and config.validation is not None
            self._recorrupted_inference = None
            if declared:
                for field, build in self._SCORING_ESTIMATORS.items():
                    if getattr(config.validation.scoring, field) is not None:
                        self._recorrupted_inference = getattr(self, build)(config)
        return self._recorrupted_inference or None

    #: ``validation.scoring`` field -> the method that resolves and builds its estimator.
    _SCORING_ESTIMATORS: ClassVar[dict[str, str]] = {
        "recorrupted_inference": "_build_recorrupted_inference",
        "test_time_optimization": "_build_test_time_refinement",
    }

    def _build_recorrupted_inference(self, config: Any) -> RecorruptedInference:
        spec = resolve_recorrupted_inference(config)
        logger.info(
            "[validation] recorrupted_inference: ON (%s); every scored output, "
            "pred_alt included, is the mean over the recorruptions.",
            spec.describe(),
        )
        return RecorruptedInference(spec)

    def _build_test_time_refinement(self, config: Any) -> TestTimeRefinement:
        from spectramr.infrastructure.optimization.tto.objectives import TTO_OBJECTIVES

        spec: TestTimeSpec = resolve_test_time_optimization(config)
        generator = self.generator_model
        bloch = getattr(unwrap_model(generator), "bloch", None)
        if bloch is None:
            raise ValueError(
                "validation.scoring.test_time_optimization renders through the generator's "
                f"Bloch layer, and {type(unwrap_model(generator)).__name__} has none."
            )
        logger.info("[validation] test_time_optimization: ON (%s).", spec.describe())
        return TestTimeRefinement(spec, TTO_OBJECTIVES[spec.objective](bloch), generator)

    def _no_identity_baseline(self) -> str | None:
        """Why the input is no baseline whatever its shape; None when only the shape decides."""
        return None

    def _zero_filled_baseline_metrics(
        self, input_batch, target_batch, computer, transform_fn, val_config
    ) -> dict[str, float]:
        """``val_zf_<metric>``: the input graded against the target like a prediction.

        For a loader-masked k-space arm the input IS the zero-filled measurement;
        for an image-to-image arm it is the identity baseline. Both answer "did
        the model beat what it was handed?". Not applicable (reported once, then
        silent) when the input cannot be brought to the target's shape by the
        arm's own metric transform -- an SR arm whose input is a smaller image.
        """
        if input_batch is None or target_batch is None:
            return {}
        zf_in = fold_depth(input_batch)[0]
        try:
            if reason := self._no_identity_baseline():
                raise ValueError(reason)
            zf_tgt = fold_depth(target_batch)[0]
            if transform_fn:
                zf_in, zf_tgt = transform_fn(zf_in, zf_tgt, val_config)
            if zf_in.shape != zf_tgt.shape:
                raise ValueError(f"input {tuple(zf_in.shape)} vs target {tuple(zf_tgt.shape)}")
            baseline = computer.compute(zf_in, zf_tgt, only=self._ZF_BASELINE_METRICS)
        except oom_exceptions():
            raise
        except Exception as exc:
            if not self._zf_baseline_not_applicable_reported:
                self._zf_baseline_not_applicable_reported = True
                logger.info(
                    "[ModelValidationMixin] zero-filled/identity baseline not applicable "
                    "for this arm (%s); no val_zf_* columns will be reported.",
                    exc,
                )
            return {}
        return {f"val_zf_{k}": v for k, v in baseline.items()}

    """Mixin for standardized model validation logic.

    Provides a template method `validation_step` that orchestrates:
    1. Batch unpacking
    2. Prediction generation (via hook)
    3. Metric computation
    4. Error handling
    """

    #: True when ``_validation_forward`` reads the measurement from the batch
    #: context instead of the tensor it is handed (EI, SSDU); the second-repetition
    #: forward then gets a context that carries ``input_alt`` as its measurement.
    validation_reads_context_measurement: bool = False

    def _alternate_validation_context(
        self, batch_context: dict[str, Any], alternate: torch.Tensor
    ) -> dict[str, Any]:
        """The context the forward on ``input_alt`` runs on (#2593)."""
        if not self.validation_reads_context_measurement:
            return batch_context
        return with_measurement(batch_context, alternate)

    def _context_metric_prediction(
        self, raw: torch.Tensor, batch_context: dict[str, Any]
    ) -> tuple[torch.Tensor, str]:
        """``(tensor, domain)`` the context metrics grade, from the folded raw output.

        The model's output as it stands, in ``model.output_type``. A strategy whose
        output is not what those metrics read overrides this: the Rep-BV metrics
        read coil k-space, and an image network's SENSE-combined ``x_hat``
        has to be re-expanded to ``F S x_hat`` before they can grade it (#2509).
        """
        del batch_context
        return raw, self.state.config.model.output_type

    def undersampled_input(
        self, input_batch: torch.Tensor, batch_context: dict[str, Any]
    ) -> torch.Tensor:
        """What the model measures of ``input_batch``: forwarded, and shown as the baseline."""
        return input_batch

    def _generator_validation_forward(
        self, generator: torch.nn.Module, lr_image: torch.Tensor, forward_kwargs: dict[str, Any]
    ) -> Any:
        """The one validation forward for a generator: windowed to training, else chunked."""
        return validation_forward(generator, lr_image, self.config, forward_kwargs)

    @abstractmethod
    def _validation_forward(
        self,
        input_batch: torch.Tensor,
        batch_context: dict[str, Any],
        **kwargs: Any,
    ) -> torch.Tensor:
        """Forward pass for validation.

        ``input_batch`` is already measured (``undersampled_input``); it is not undersampled here.

        Args:
            input_batch: Input tensor
            batch_context: Batch context dictionary
            **kwargs: Additional arguments

        Returns:
            Generated output tensor
        """
        pass

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Performs a single validation step with evaluation metrics.

        Args:
            input_batch: Optional pre-unpacked input
            target_batch: Optional pre-unpacked target
            batch_data: The whole validation batch. Declared by name because the
                loop forwards it only to a ``validation_step`` that asks for it
                (``select_validation_extra_fields``); it is read only for the
                fields metrics declare in ``needs`` and for the coil maps the
                ``coil_manifold_projection`` knob projects onto.
            **kwargs: Additional context (e.g. batch_context)

        Returns:
            Dictionary of computed metrics
        """
        batch = (input_batch, target_batch)
        # POP (not get): _forward below re-forwards **kwargs to _validation_forward
        # and also passes batch_context positionally. With .get, a caller that supplies
        # batch_context= (the cross-field / field-flow / field-bridge validation_step
        # overrides do) would hit "multiple values for argument 'batch_context'".
        batch_context = kwargs.pop("batch_context", None)

        # Unpack if needed
        if input_batch is None or target_batch is None:
            # Assume self._unpack_batch exists (from BatchPreparationMixin)
            unpack_fn = self._unpack_batch
            if unpack_fn:
                lr, hr = unpack_fn(batch)
                input_batch = pick_present(input_batch, lr)
                target_batch = pick_present(target_batch, hr)

        # Fail gracefully if still missing
        if input_batch is None or target_batch is None:
            logger.warning(
                "[ModelValidationMixin] _unpack_batch returned None for input/target. "
                "Batch type=%s, keys=%s. Returning empty metrics.",
                type(batch).__name__,
                list(batch.keys()) if isinstance(batch, dict) else "N/A",
            )
            return {}

        # Same model-domain conversion and pre_model chain as train_step: validation grades
        # the tensors the model trained on.
        loaded_input = input_batch
        input_batch = validation_prepared_input(self, input_batch)
        raw_input = input_batch
        input_batch = apply_pre_model(self.adapter_chains, input_batch)
        target_batch = apply_pre_loss_target(self.adapter_chains, target_batch)
        post_model_context = PostModelContext(
            input_shape=tuple(raw_input.shape), target_shape=tuple(target_batch.shape)
        )
        # The pair ``train_step`` hands the loss, taken before depth folds into the batch.
        objective_input = interleave_complex_channels(input_batch)
        objective_target = interleave_complex_channels(target_batch)

        self.generator_model.eval()
        # Prepare context if missing
        if batch_context is None:
            batch_context = {"use_dc": False, "measured_kspace": None}

        config = self.state and self.state.config

        # input_batch's own measurement, built by its first forward (inside the fixed draws).
        measured: torch.Tensor | None = None

        def _forward(x: torch.Tensor, ctx: dict[str, Any] | None = None) -> torch.Tensor:
            nonlocal measured
            # A sampler that draws from the global RNG scores this batch alike on every pass.
            forward_kwargs = (
                {**kwargs, "batch_data": batch_data} if self.validation_forward_takes_batch_data else kwargs
            )
            context = batch_context if ctx is None else ctx
            with fixed_validation_draws(x.device, kwargs.get("batch_idx")):
                # A recorrupted or alternate input is measured on its own.
                own = x is input_batch and ctx is None
                if not own:
                    seen = self.undersampled_input(x, context)
                elif measured is None:
                    seen = measured = self.undersampled_input(x, context)
                else:
                    seen = measured
                out = self._validation_forward(seen, context, **forward_kwargs)
            # Tuple-returning models (DisentangledMRI, VAE) and dict-returning ones.
            out = reconstruction_output(out)
            return apply_post_model(self.adapter_chains, out, post_model_context)

        # The arm's estimator: the model itself, or its mean over recorruptions.
        estimator = self._scoring_estimator(config)
        if (
            estimator is not None
            and not isinstance(estimator, TestTimeRefinement)
            and self.validation_reads_context_measurement
        ):
            # The estimator recorrupts the tensor it hands the forward; a strategy
            # that reads y from the context would run J identical forwards.
            raise ValueError(
                f"{type(self).__name__} reads its measurement from the batch context, so "
                "validation.scoring.recorrupted_inference would average J copies of one "
                "output. Drop the knob for this arm."
            )

        def _estimate(
            x: torch.Tensor, batch_key: int | None = None, ctx: dict[str, Any] | None = None
        ) -> torch.Tensor:
            # A refinement reads this batch's own measurement; the alternate forward has none.
            if estimator is None or (ctx is not None and isinstance(estimator, TestTimeRefinement)):
                return _forward(x, ctx)
            return estimator.predict(lambda z: _forward(z, ctx), x, batch_data, batch_key=batch_key)

        # The batch index reseeds the draws, so every epoch scores this batch under
        # the same recorruptions; the pred_alt call below continues the stream.
        with scored_reconstruction():
            hr_fakes = _estimate(input_batch, kwargs.get("batch_idx"))

        if hr_fakes is None:
            logger.warning(
                "[ModelValidationMixin] _validation_forward returned None. Cannot compute metrics."
            )
            return {}
        if self.adapter_chains.get("post_model"):
            # The output is back in the pre-model layout, so the input it is scored
            # beside (baseline, test slices) is the one before pre_model.
            input_batch, measured = raw_input, None
        if measured is None:  # only other inputs were forwarded, or the baseline is pre-adapter
            measured = self.undersampled_input(input_batch, batch_context)

        # Ensure tensors are on the same device
        if target_batch is not None and hr_fakes.device != target_batch.device:
            hr_fakes = hr_fakes.to(target_batch.device)

        # Optional output range enforcement
        if output_range_enforced(config):
            hr_fakes = clamp_to_range(hr_fakes, enable=True, telemetry=False)

        # Depth folds into the batch once, here, so the projection, the context
        # metrics and the image metrics all see the (B, C, H, W) layout.
        hr_fakes, depth = fold_depth(hr_fakes)
        input_batch, _ = fold_depth(input_batch)
        measured, _ = fold_depth(measured)
        loaded_input, _ = fold_depth(loaded_input)
        if target_batch is not None:
            target_batch, _ = fold_depth(target_batch)

        # Compute Metrics
        metrics = {}
        val_config = config.validation if config else None
        compute_img_metrics = val_config.scoring.enable_image_metrics if val_config else True

        # The network's own output, kept before any projection: the certificate
        # metrics read THAT (a residual measured after projecting would be 0);
        # every other metric, image or context, grades the projected output.
        raw_prediction = hr_fakes
        projector = None
        if val_config is not None and val_config.scoring.coil_manifold_projection:
            hr_fakes, maps_key = project_prediction(hr_fakes, batch_data, config.model.output_type)

            def projector(x: torch.Tensor) -> torch.Tensor:
                return project_prediction(x, batch_data, config.model.output_type)[0]

            if not self._coil_projection_logged:
                self._coil_projection_logged = True
                logger.info(
                    "[validation] coil_manifold_projection: ON, maps from batch key %r; "
                    "every metric grades the projected output except the null-space "
                    "certificate, which reads the raw one.",
                    maps_key,
                )

        if target_batch is not None and getattr(self, "_condition_probe", None) is not None:
            # One condition_index per item, so a volume is scored whole, not per slice.
            volumes = (unfold_depth(x, depth) for x in (hr_fakes, measured, target_batch))
            self._observe_condition(*volumes, batch_data, kwargs.get("batch_idx"))

        # Attached by the held-out test pass only: every test slice is rendered and guarded.
        test_writer = getattr(self, "_test_slice_writer", None)
        if test_writer is not None and target_batch is not None:
            feed_test_slice_writer(
                self,
                test_writer,
                input_batch=measured,
                prediction=hr_fakes,
                target=target_batch,
                val_config=val_config,
                batch_data=batch_data,
                batch_index=kwargs.get("batch_idx"),
            )

        if compute_img_metrics and target_batch is not None:
            computer = self.validation_metrics_computer
            if computer and not computer.get_metric_names():
                # Every requested name is strategy-emitted (#2839). Skipping here
                # also keeps the fallback PSNR below from scoring what was not asked for.
                computer = None
            context_names: tuple[str, ...] = ()
            if computer:
                # Outside the `try` below on purpose: a context metric missing its
                # maps is a wiring defect and must fail the batch, not degrade to
                # the fallback PSNR. Run first, since `compute` clears
                # `last_not_applicable` per call and the full pass should own it.
                context_names = context_metric_names(computer)
                if context_names and self.adapter_chains.get("post_model"):
                    # Their alternate forward takes a model input, not the pre-model one.
                    raise ValueError(
                        f"Context metrics {list(context_names)} are not supported with "
                        "adapters.post_model; drop one of them."
                    )
                if context_names:
                    graded, domain = self._context_metric_prediction(raw_prediction, batch_context)

                    def _graded_forward(x: torch.Tensor) -> torch.Tensor:
                        alt_context = self._alternate_validation_context(batch_context, x)
                        x = validation_prepared_input(self, x)
                        return self._context_metric_prediction(
                            fold_depth(_estimate(x, ctx=alt_context))[0], alt_context
                        )[0]

                    metrics.update(
                        compute_context_metrics(
                            computer,
                            context_names,
                            graded,
                            target_batch,
                            input_batch,
                            batch_data,
                            config.model,
                            _graded_forward,
                            loaded_input=loaded_input,
                            simulated_scan=simulates_scans(config),
                            change_probe=val_config.scoring.change_probe if val_config else None,
                            reads_kspace=config.model.input_type == "kspace"
                            or self.validation_reads_context_measurement,
                            projected=projector,
                            signal_domain=domain,
                            image_prediction=(
                                raw_prediction if config.model.output_type == "image" else None
                            ),
                            noise_cov=(
                                validation_noise_covariance(config, batch_data, graded)
                                if metrics_needing_noise_cov(context_names)
                                else None
                            ),
                        )
                    )
            if computer:
                views = self._metric_transform_views(
                    hr_fakes, target_batch, val_config, batch_data=batch_data
                )

                # Evidential UNets output 4 parameters (mean, var, alpha, beta)
                # We only want to compute structural metrics on the predicted mean
                if (
                    getattr(config.model, "model_type", "") == "evidential_unet"
                    and views.pred.shape[1] > views.target.shape[1]
                ):
                    views = views._replace(pred=views.pred[:, : views.target.shape[1]])

                if context_names:
                    plain = [n for n in computer.get_metric_names() if n not in context_names]
                    computed = views.compute(computer, only=plain)
                else:
                    computed = views.compute(computer)

                # Apply prefix 'val_'
                for k, v in computed.items():
                    metrics[f"val_{k}"] = v

                transform = functools.partial(self._apply_metric_transforms, batch_data=batch_data)
                # Zero-filled / identity baseline (cohort review 2026-09-02,
                # T0.7): the INPUT, graded exactly like the prediction on the
                # cheap full-reference metrics the arm already computes. A
                # model scoring below its own input is the failure every
                # dashboard was green on (experiment_11_attention_none,
                # 2026-08-18); the cold-diffusion path emits its own from the
                # masked measurement and says so with ``_owns_zero_filled_baseline``.
                if not getattr(self, "_owns_zero_filled_baseline", False):
                    metrics.update(
                        self._zero_filled_baseline_metrics(
                            measured,
                            target_batch,
                            computer,
                            transform,
                            val_config,
                        )
                    )

                if val_config is not None and val_config.scoring.coil_support_metrics:
                    zero_filled = transform(measured, target_batch, val_config)
                    pairs = {"val_support_": views[:2], "val_zf_support_": zero_filled}
                    metrics.update(coil_support_scores(pairs, batch_data, computer))

        if isinstance(estimator, TestTimeRefinement):
            metrics.update(estimator.metrics())

        # A refinement does not drive selection: val_loss grades the network's own output.
        objective_prediction = raw_prediction
        if isinstance(estimator, TestTimeRefinement) and estimator.unrefined is not None:
            objective_prediction = fold_depth(estimator.unrefined)[0].to(raw_prediction.device)
            if output_range_enforced(config):
                objective_prediction = clamp_to_range(
                    objective_prediction, enable=True, telemetry=False
                )

        # ``val_loss`` is the training objective on this batch (one owner); a failure raises.
        if target_batch is not None:
            metrics["val_loss"] = validation_objective(
                self,
                objective_input,
                objective_target,
                objective_prediction,
                batch_context,
                batch_data,
                batch_idx=kwargs.get("batch_idx"),
            )

        return metrics
