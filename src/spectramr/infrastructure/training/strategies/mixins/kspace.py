"""
K-Space Mixin Module

This module contains the KspaceMixin for K-Space domain handling and Cold Diffusion logic.
"""

import logging
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from spectramr.config.schemas.model import is_kspace_cold_diffusion
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import align_scale_to_batch, read_batch_field
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
from spectramr.data.normalization.loader_state import (
    UNNORMALIZED_EVIDENCE,
    LoaderNormalization,
    loader_normalization,
)
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    apply_pre_loss_target,
    apply_pre_model,
    declared_chain_domain,
)
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.utils.data_adapters import TorchIOAdapter
from spectramr.infrastructure.training.utils.input_conversion import refuse_second_inverse

from .utils import _get_config_value, interleave_complex_channels

if TYPE_CHECKING:
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

logger = logging.getLogger(__name__)


def declared_rep_fusion(strategy: Any) -> Any:
    """The repetition-fusion module the arm declares on its generator, or ``None``.

    The one owner of this lookup: the validation 5-D fold and the construction-time
    adapter refusal both read it.
    """
    gen = getattr(strategy, "generator_model", None)
    if gen is None:
        return None
    if hasattr(gen, "module"):
        gen = gen.module
    rep_fusion = getattr(gen, "rep_fusion", None)
    if rep_fusion is None:
        backbone = getattr(gen, "backbone", None)
        # A bridge may hold the untrained pre-#3363 module only so an old
        # checkpoint resumes; fuse through it only when the arm declared it.
        if backbone is not None and getattr(backbone, "rep_fusion_declared", True):
            rep_fusion = getattr(backbone, "rep_fusion", None)
    return rep_fusion


def _assert_declared_lines(
    memo: dict,
    process: Any,
    kspace: torch.Tensor,
    batch_data: Any,
    declared: Any,
) -> None:
    """Assert on the device that each row acquired its declared line count. No host read.

    The expected counts are built once per (contrasts, rows, device) and kept in ``memo``.
    """
    from spectramr.models.diffusion.acquired_line_budget import declared_counts

    if declared == "measured":
        return
    acquired = process.acquired_lines(kspace)
    if acquired is None:
        return
    contrasts = read_batch_field(batch_data, "contrast")
    if isinstance(contrasts, str):
        contrasts = [contrasts]
    names = tuple(str(c) for c in contrasts) if contrasts else None
    slot = (names, int(acquired.shape[0]), str(acquired.device))
    expected = memo.get(slot)
    if expected is None:
        counts = declared_counts(declared, int(acquired.shape[0]), list(names) if names else None)[1]
        expected = memo[slot] = torch.tensor(counts, device=acquired.device)
    # CUDA caps an async-assert message at 255 characters.
    message = (
        "data.acquisition.acquired_pe_lines disagrees with a batch's acquired line count. "
        "Re-measure with scripts/physics/measure_phase_encode_axis.py --arm <yaml> (#2160)."
    )
    try:
        torch._assert_async((acquired.sum(-1) == expected).all(), message)
    except RuntimeError as exc:  # raised here on CPU; an accelerator asserts on device
        raise ValueError(message) from exc


class KspaceMixin:
    #: ``_prepare_model_input`` ran ``kspace_to_image`` on this batch. The declared model
    #: domain is not that fact: it also reads "image" for real-stacked k-space left as is.
    _input_converted_to_image: bool = False

    #: False on a class whose ``train_step`` never runs ``_prepare_model_input`` (it feeds the
    #: model the loaded input as is); ``base.train_step`` and the validation path both read it.
    prepares_model_input: ClassVar[bool] = True

    #: Why this class's ``validation_step`` does not run ``validation_prepared_input`` although
    #: training prepares the input (it builds the model input from the target or from noise).
    #: ``None`` means validation prepares; the Bend mirror test checks both directions.
    validation_skips_input_preparation: ClassVar[str | None] = None

    # NOTE: no ``applies_undersampling`` here. ``BaseTrainingStrategy`` mixes this
    # class in for EVERY strategy, and ``generate_and_process_mask`` below is
    # called only by the diffusion strategy; the flag belongs on the classes
    # that call it (cohort review 2026-09-02, T0.6).

    """Mixin for K-Space domain handling and Cold Diffusion logic."""

    def _prepare_model_input(
        self: "BaseTrainingStrategy",
        data: Any,
    ) -> torch.Tensor:
        """Prepare input for model, handling domain adaptation if needed."""
        self._input_converted_to_image = False
        # 1. A collated mapping or TrainingBatch carries the model input under "input".
        if not isinstance(data, torch.Tensor) and hasattr(data, "get"):
            value = read_batch_field(data, "input")
            if value is None:
                raise KeyError("_prepare_model_input: the batch carries no 'input' field")
            return value

        # 2. Handle Tensor Input
        input_batch = data

        model_domain = _get_config_value(self.config, "model.model_domain", "image").lower()

        is_input_kspace = False
        if isinstance(input_batch, torch.Tensor):
            if input_batch.is_complex():
                # Truly complex-typed tensor — definitely k-space
                is_input_kspace = True
            elif (
                input_batch.dim() in (4, 5)
                and input_batch.shape[1] % 2 == 0
                and _get_config_value(self.config, "model.input_type", "image").lower() == "kspace"
            ):
                # Real-stacked complex k-space ``(R0, I0, R1, I1, ...)``, 4-D or a
                # ``(B, C, H, W, D)`` volume with channels on axis 1, has an
                # EVEN channel count: 2 for a single (virtual) coil, 8 for the
                # 4-coil M4Raw ``experiment_11`` cohort, 16 for cross_contrast.
                # The layout is ambiguous from dtype/shape alone (could be
                # real/imag k-space or an even-channel image), so we trust the
                # config: classify as k-space iff ``input_type == "kspace"``.
                # This prevents a double-FFT when the data pipeline already
                # produces k-space real/imag channels.
                #
                # 2026-06-28 doubled-brain fix: the guard previously required
                # ``shape[1] == 2``, so the 8/16-ch multi-coil arms were
                # misclassified as image and ``image_to_kspace`` (``fft2c``)
                # applied a SECOND forward FFT. Because ``F{F{img}} = img(-x)``,
                # the model's "prepared k-space" became a 180-deg-rotated image
                # (Parseval-preserved std, spread DC) while validation did not
                # double-FFT — the train/val mismatch behind the whole cohort's
                # doubled/garbled outputs.
                is_input_kspace = True

        # A declared pre_model image->k-space bridge is the one owner of that FFT; applying
        # fft2c here as well composes two (fft2c twice is img(-x)), so this step defers.
        if declared_chain_domain(getattr(self.config, "adapters", None), "pre_model") == "kspace":
            if is_input_kspace:
                raise ValueError(
                    "adapters.pre_model declares an image->k-space bridge, but the input already "
                    f"reads as k-space (dtype={input_batch.dtype}, model.input_type="
                    f"{_get_config_value(self.config, 'model.input_type', 'image')!r}), so the "
                    "model would see a second FFT. Remove the adapter or correct the input type."
                )
            return input_batch

        if model_domain not in ("image", "kspace"):
            raise ValueError(
                f"model.model_domain={model_domain!r} is not a domain this step converts to; "
                "declare 'image' or 'kspace'."
            )

        if (model_domain == "kspace" and is_input_kspace) or (
            model_domain == "image" and not is_input_kspace
        ):
            return input_batch

        if model_domain == "kspace" and not is_input_kspace:
            kspace = fft2c(input_batch)
            if kspace.is_complex():
                if kspace.dim() == 4:
                    kspace = torch.view_as_real(kspace).permute(0, 1, 4, 2, 3).contiguous()
                    B, C, D, H, W = kspace.shape
                    kspace = kspace.view(B, C * D, H, W)
                elif kspace.dim() == 3:
                    kspace = torch.view_as_real(kspace).permute(0, 3, 1, 2).contiguous()
            return kspace

        elif model_domain == "image" and is_input_kspace:
            if input_batch.dim() == 5:
                # ifft2c reads the last two axes, which are (W, D) in this layout.
                raise ValueError(
                    "_prepare_model_input: a (B, C, H, W, D) k-space volume cannot be converted "
                    f"to an image-domain model input here (got {tuple(input_batch.shape)}); serve "
                    "2-D slices or declare model.model_domain: kspace."
                )
            generator = getattr(getattr(self, "env", None), "generator", None)
            if getattr(unwrap_model(generator), "takes_kspace", False) is True:
                raise ValueError(
                    f"{_get_config_value(self.config, 'model.model_type', 'the model')}: the solver "
                    "takes k-space, and model.model_domain is 'image' (the default), so it would be "
                    "handed per-coil images. Declare model.model_domain: kspace."
                )
            refuse_second_inverse(self.config, f"input dtype {input_batch.dtype}")
            image = ifft2c(input_batch)
            self._input_converted_to_image = True
            if image.is_complex():
                if image.dim() == 4:
                    image = torch.view_as_real(image).permute(0, 1, 4, 2, 3).contiguous()
                    B, C, D, H, W = image.shape
                    image = image.view(B, C * D, H, W)
                elif image.dim() == 3:
                    image = torch.view_as_real(image).permute(0, 3, 1, 2).contiguous()
            return image

        raise AssertionError("unreachable: model_domain and is_input_kspace are exhaustive")

    def _is_cold_diffusion(self: "BaseTrainingStrategy") -> bool:
        """Check if current model is a k-space cold diffusion model."""
        model = getattr(self.config, "model", None)
        return model is not None and is_kspace_cold_diffusion(getattr(model, "model_type", None))

    def setup_kspace_components(self: "BaseTrainingStrategy") -> None:
        """Initialize K-Space specific components (Mask Generator, Data Consistency).

        Took a ``num_timesteps`` argument until the mask generator moved to the
        model (#2056). The process was built from the same
        ``training.diffusion.timesteps``, so the parameter became a second way
        to state one value and nothing read it (non-negotiable 8).
        """
        if not self._is_cold_diffusion():
            return

        generator = self.env.generator
        # Through unwrap_model: a DDP/DP wrapper hides dc_layer, and the probe then
        # reported a model that owns one as having none.
        inner = unwrap_model(generator)
        if hasattr(inner, "dc_layer") and inner.dc_layer is not None:
            self.dc_layer = inner.dc_layer
            if hasattr(self, "logging_service"):
                self.logging_service.log_info(
                    f"🧲 Data Consistency: Using model-integrated {type(self.dc_layer).__name__}"
                )
        else:
            self.dc_layer = None

            # Check physics config (SSOT v6.0)
            is_dc_enabled = False
            if hasattr(self.config, "physics") and self.config.physics is not None:
                # Direct access for Pydantic schema
                is_dc_enabled = getattr(self.config.physics.data_consistency, "enabled", False)

            if hasattr(self, "logging_service") and is_dc_enabled:
                self.logging_service.log_warning(
                    "🧲 Data Consistency: Enabled in config but NOT found in model. Skipping strategy-side DC."
                )

        # The mask generator is BORROWED from the model, never rebuilt (#2056).
        # Both sides resolved the same ``undersampling:`` block through the same
        # allowlist, so the two instances agreed on every accelerator kwarg --
        # which is why the duplication survived: it showed only as
        # ``Creating Accelerator`` logged twice per run. What a strategy-owned
        # copy can never share is the knobs the ACCELERATOR does not carry:
        # ``accelerator_kwargs_from_config`` drops ``enable_dynamic_mask`` by
        # design, because the per-sample seed jitter lives in
        # ``KSpaceUndersamplingProcess.q_sample``. One object, and
        # ``self.training`` decides whether the pattern jitters.
        unwrapped = unwrap_model(generator)
        process = getattr(unwrapped, "kspace_process", None)
        if process is None:
            raise ValueError(
                f"{self.config.model.model_type!r} routes through the cold-diffusion "
                f"setup, but its generator {type(unwrapped).__name__} exposes no "
                f"'kspace_process' to take the mask generator from. Building a second "
                f"one here is what #2056 removed: it would resolve the same "
                f"'undersampling:' block through a second code path nothing compares "
                f"against, and would miss every knob the accelerator does not carry."
            )
        self.mask_generator = process.mask_generator

        pattern = self.mask_generator.default_pattern
        accelerator_kwargs = self.mask_generator._accelerator_kwargs

        if pattern == "multi_mask" and hasattr(self, "logging_service"):
            self.logging_service.log_warning(
                "Using 'multi_mask' pattern - ensure KSpaceMaskGenerator supports it",
                model_type=self.config.model.model_type,
            )

        if hasattr(self, "logging_service"):
            # ``density_power`` is flattened into the kwargs, not nested under a
            # ``schedule_kwargs`` key — reading it from a nested dict reported
            # "default" for every arm that set it.
            self.logging_service.log_info(
                f"🔧 Acceleration config: type={pattern}, "
                f"density_power={accelerator_kwargs.get('density_power', 'default')}, "
                f"schedule={accelerator_kwargs.get('acceleration_schedule', 'default')}, "
                f"schedule_power={accelerator_kwargs.get('schedule_power', 'default')}, "
                f"max_accel={accelerator_kwargs.get('max_acceleration', 'default')}, "
                f"seed={accelerator_kwargs.get('seed', 'default')}"
            )

    def _check_acquired_lines(
        self: "BaseTrainingStrategy", kspace: torch.Tensor, batch_data: Any, split: str
    ) -> None:
        """Check ``data.acquisition.acquired_pe_lines`` against every ``split`` batch (#2160).

        ``kspace`` is plane-last and not yet masked. The first batch of a split takes one
        host read; its verdict, with the realised R per rung, joins the process's
        line-axis record, which the snapshot provenance stamps. Later batches are
        asserted on the device (:meth:`_assert_declared_lines`). Arms without a line mask
        or a declared block skip it.
        """
        from spectramr.models.diffusion.acquired_line_budget import check_declared_lines

        gen = getattr(self, "generator_model", None)
        gen = getattr(gen, "module", gen)
        process = getattr(gen, "kspace_process", None)
        key = f"{split}_acquired_lines"
        if not hasattr(process, "acquired_lines"):
            return
        acquisition = getattr(self.config.data, "acquisition", None)
        if key in process.line_axis_gate:
            if acquisition is not None:
                memo = vars(self).setdefault("_declared_line_counts", {})
                _assert_declared_lines(memo, process, kspace, batch_data, acquisition.acquired_pe_lines)
            return
        acquired = process.acquired_lines(kspace)
        if acquisition is None or acquired is None:
            return
        contrasts = read_batch_field(batch_data, "contrast")
        if isinstance(contrasts, str):
            contrasts = [contrasts]
        verdict = check_declared_lines(
            acquisition.acquired_pe_lines, acquired, list(contrasts) if contrasts else None
        )
        plane = tuple(kspace.shape[-2:])
        # Every declared scan, not this batch, bounds the budget: each count is checked.
        declared = acquisition.acquired_pe_lines
        counts = verdict["measured"] if declared == "measured" else (
            list(declared.values()) if isinstance(declared, dict) else [declared]
        )
        if hasattr(process, "realised_r_over_acquired"):
            verdict["rung_realised_r"] = process.realised_r_over_acquired(plane, counts)
        process.line_axis_gate[key] = verdict
        if declared != "measured" and hasattr(process, "check_core_budget"):
            for count in sorted({int(c) for c in counts}):
                process.check_core_budget(count, plane)

    def _gate_validation_line_axis(
        self: "BaseTrainingStrategy", input_batch: torch.Tensor, batch_data: Any = None
    ) -> None:
        """Run the k-space process's line-axis gate on the first validation batch.

        The validation input is the delivered k-space before any mask is applied,
        so its never-acquired lines are the data's own (#2160). A 5-D batch is
        ``(B, C, H, W, D)`` here, so the depth axis moves off the plane first.
        Arms without a ``kspace_process`` have no line mask to check.
        """
        gen = getattr(self, "generator_model", None)
        gen = getattr(gen, "module", gen)
        process = getattr(gen, "kspace_process", None)
        check = getattr(process, "check_line_axis", None)
        if check is None:
            return
        plane_last = input_batch.movedim(-1, 1) if input_batch.dim() == 5 else input_batch
        if "validation" not in process.line_axis_gate:
            check(plane_last, "validation")
        self._check_acquired_lines(plane_last, batch_data, "validation")

    def _batch_is_already_normalized(
        self: "BaseTrainingStrategy",
        batch_data: Any,
        kspace_scale: Any,
        current_step: int,
    ) -> bool:
        """Did the DATA PIPELINE normalize this batch, or only publish a scale?

        This used to be ``kspace_scale is not None``, which conflates two very
        different batches. ``KSpaceNormalizationTransform`` publishes the scale it
        divided by; ``M4RawRepetitionDataset`` publishes an *identity*
        ``kspace_scale = 1.0`` precisely to say "the data leaves the dataset
        unnormalized" (so the published scale always matches the served tensor).
        Presence is therefore not evidence, and reading it as evidence skipped
        ``apply_kspace_normalization`` on exactly the batches that needed it: the
        model then trained on raw k-space, keeping the ~200x DC-vs-periphery
        dynamic range that ``enable_log_scaling`` exists to compress, and
        threading ``scale = 1.0`` downstream as though it were real.

        That is the failure mode ``experiment_11_attention_none`` recorded — its
        step-6 snapshot shows the batch reaching ``train_step`` at
        ``abs_max 2406.9 / std 8.67``, while this arm's own transform chain maps
        the same raw magnitudes to ``2.46 / 0.041``. A ``log1p``-compressed
        float32 tensor cannot exceed ``ln(FLT_MAX) ~ 88.7`` at all (and only
        ``~44`` through this module's ``sqrt(R^2 + I^2)``), so that batch was
        provably never compressed.

        The evidence is read by
        :func:`~spectramr.data.normalization.loader_state.loader_normalization`,
        which the base strategy's snapshot emitters share. An identity scale
        means nothing was divided, and re-running the divide is a no-op rather
        than a double-application, so falling through is safe.

        **Every** route to ``False`` announces itself, because each one means the
        declared transform's output is not reaching ``train_step`` and the
        strategy is silently compensating for the data layer. There are three,
        and only one of them used to warn:

        * an explicit ``kspace_normalized=False`` — the pipeline answered, and
          the answer contradicts the declaration;
        * no ``kspace_scale`` and no marker — the pipeline cannot say;
        * an identity ``kspace_scale`` and no marker — the pipeline cannot say.

        The first is the loudest signal available and was the *silent* one: it
        returned before either warning could fire, which is exactly how
        ``experiment_11_attention_none`` (whose dataset publishes ``False``)
        reached 30,000 iterations with a mosaic of DC blobs and nothing in the
        log (CLAUDE.md #3, #4; issues #1211, #1213).
        """
        verdict = loader_normalization(batch_data, kspace_scale)
        if verdict is LoaderNormalization.APPLIED:
            return True
        observed, diagnosis = UNNORMALIZED_EVIDENCE[verdict]
        self._warn_batch_reached_step_unnormalized(
            current_step, observed=observed, diagnosis=diagnosis
        )
        return False

    def _warn_batch_reached_step_unnormalized(
        self: "BaseTrainingStrategy",
        current_step: int,
        *,
        observed: str,
        diagnosis: str,
    ) -> None:
        """Announce, once per run, that the strategy is normalizing for the data layer.

        Rate-limited to a single emission: silence cost a 30,000-iteration run,
        and 30,000 warnings would cost the next one. One flag guards all three
        states, so the loop pays one bool test (CLAUDE.md #9).

        ``observed`` states what the batch actually carried and ``diagnosis`` why
        that implicates the transform, because the three states point at
        different wiring faults and a message that merged them would send the
        reader to the wrong place.
        """
        if getattr(self, "_warned_batch_unnormalized", False):
            return
        self._warned_batch_unnormalized = True
        self.logging_service.log_warning(
            f"[Step {current_step}] batch {observed}, while "
            f"data.processing.enable_kspace_normalization is true. {diagnosis}. "
            f"Treating the batch as UNNORMALIZED and normalizing in the "
            f"strategy — which keeps this run off raw k-space but also MASKS "
            f"the upstream defect, so do not read a healthy loss as evidence "
            f"the data layer is wired (issue #1213). Check that the transform "
            f"chain built for this dataset is the one the dataloader actually "
            f"uses. Logged once per run."
        )

    def _prepare_validation_data(
        self: "BaseTrainingStrategy",
        batch: Any,
        input_batch: torch.Tensor | None,
        target_batch: torch.Tensor | None,
        batch_data: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare and normalize validation data tensors."""
        if input_batch is None or target_batch is None:
            lr, hr = self._unpack_batch(batch)
            input_batch = lr if input_batch is None else input_batch
            target_batch = hr if target_batch is None else target_batch

        in_channels = (
            self.config.model.in_channels if hasattr(self.config.model, "in_channels") else 2
        )
        raw_input, raw_target = input_batch, target_batch
        input_batch = TorchIOAdapter.to_batch_format(raw_input, in_channels)
        target_batch = TorchIOAdapter.to_batch_format(raw_target, in_channels)
        self._gate_validation_line_axis(input_batch, batch_data)
        if any(self.adapter_chains.get(hook) for hook in ("pre_model", "pre_loss_target")):
            # Training applies the chains (then the complex guard) to the raw batch in
            # base.train_step, before rep_fusion and the k-space scale below. They run here on
            # the raw tensors: to_batch_format would mangle a 4-D tensor whose channel count a
            # chain changes, so only a 5-D result is folded.
            input_batch = interleave_complex_channels(
                apply_pre_model(self.adapter_chains, raw_input)
            )
            target_batch = interleave_complex_channels(
                apply_pre_loss_target(self.adapter_chains, raw_target)
            )
            if input_batch.dim() == 5:
                input_batch = TorchIOAdapter.to_batch_format(input_batch, in_channels)
            if target_batch.dim() == 5:
                target_batch = TorchIOAdapter.to_batch_format(target_batch, in_channels)

        # Training's verdict and fallback, applied where training applies them: before rep_fusion.
        published_scale = None
        if self.config.data.processing.enable_kspace_normalization:
            published_scale = read_batch_field(batch_data, "kspace_scale")
            if not self._batch_is_already_normalized(batch_data, published_scale, 0):
                input_batch, target_batch, published_scale = self.apply_kspace_normalization(
                    input_batch, target_batch
                )

        # [FIX] Handle 5D tensors from dataloader (B, C, H, W, D) → (B*D, C, H, W)
        if input_batch.dim() == 5:
            b, c, h, w, d = input_batch.shape
            if hasattr(self, "logging_service"):
                self.logging_service.log_info(
                    f"[5D→4D RESHAPE] Detected 5D input_batch: ({b}, {c}, {h}, {w}, {d})"
                )

            # [FIX] Apply RepetitionFusion (if generator supports it) BEFORE flattening.
            # During training the 5D path goes through rep_fusion inside the generator.
            # During validation the generator is called with 4D input, so we must fuse here.
            rep_fusion = declared_rep_fusion(self)
            if rep_fusion is not None and d > 1:
                # input_batch: (B, C, H, W, D) – D is repetitions / slices
                # rep_fusion expects (B, C, H, W, Reps) and returns (B, C, H, W)
                input_batch = rep_fusion(input_batch)
                if hasattr(self, "logging_service"):
                    self.logging_service.log_info(
                        f"[RepFusion] Applied rep_fusion: ({b},{c},{h},{w},{d}) → {tuple(input_batch.shape)}"
                    )
                if target_batch.dim() == 5:
                    # Target: collapse repetitions by taking the first (fully sampled) rep
                    target_batch = target_batch[..., 0]
            else:
                # Fallback: naive flatten (B, C, H, W, D) → (B*D, C, H, W)
                input_batch = input_batch.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
                if target_batch.dim() == 5:
                    target_batch = target_batch.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)

        input_batch = input_batch.to(self.device, non_blocking=True)
        target_batch = target_batch.to(self.device, non_blocking=True)

        scale_factor = torch.ones(input_batch.size(0), 1, 1, 1, device=input_batch.device)

        # Channel_adapter auto-rebuilds for any input channel count — no correction needed here.

        if published_scale is not None:
            # The published scale is per SUBJECT, but ``input_batch`` may already be
            # per SLICE (``train.py._preprocess_validation_tensor`` folds depth first),
            # so it is reconciled against the tensor, never the producer's length.
            scale_factor = align_scale_to_batch(
                published_scale,
                input_batch.size(0),
                field="kspace_scale",
                device=input_batch.device,
            )

        return input_batch, target_batch, scale_factor

    def _detect_expected_input_channels(self: "BaseTrainingStrategy") -> int | None:
        """Detect actual input channels expected by the generator model.

        Inspects the generator's channel_adapter (lazily initialized on first training
        batch) to determine how many input channels it was initialized with.
        Falls back to checking backbone conv layers.

        Returns:
            Expected number of input channels, or None if cannot be determined
        """
        try:
            gen = self.generator_model
            if gen is None:
                return None

            # Unwrap DataParallel / DistributedDataParallel
            if hasattr(gen, "module"):
                gen = gen.module

            # Primary path: KSpaceColdDiffusionGenerator wraps a FourierBridgeNetwork
            # backbone that lazily initializes its channel_adapter on the first forward.
            # The flag `_channel_adapter_initialized` and the `channel_adapter` attribute
            # live on the backbone (FourierBridgeNetwork), not on the outer generator.
            backbone = getattr(gen, "backbone", None)
            if backbone is not None and getattr(backbone, "_channel_adapter_initialized", False):
                ch_adapter = getattr(backbone, "channel_adapter", None)
                if ch_adapter is not None:
                    # ChannelAdapter stores in_channels directly
                    if hasattr(ch_adapter, "in_channels"):
                        expected = int(ch_adapter.in_channels)
                        if expected > 0:
                            return expected
                    # Fallback: read from inner adapter conv weight
                    inner = getattr(ch_adapter, "adapter", None)
                    if inner is not None and hasattr(inner, "weight"):
                        expected = int(inner.weight.shape[1])
                        if expected > 0:
                            return expected

            # Also check if channel_adapter lives on the outer generator (some variants)
            if hasattr(gen, "channel_adapter") and getattr(
                gen, "_channel_adapter_initialized", False
            ):
                ch_adapter = gen.channel_adapter
                if hasattr(ch_adapter, "in_channels"):
                    expected = int(ch_adapter.in_channels)
                    if expected > 0:
                        return expected
                inner = getattr(ch_adapter, "adapter", None)
                if inner is not None and hasattr(inner, "weight"):
                    expected = int(inner.weight.shape[1])
                    if expected > 0:
                        return expected

            # Secondary path: backbone first convolution
            backbone = getattr(gen, "backbone", None)
            if backbone is not None:
                for attr in ("conv_in", "input_proj", "patch_embed"):
                    conv = getattr(backbone, attr, None)
                    if conv is not None and hasattr(conv, "weight"):
                        expected = int(conv.weight.shape[1])
                        if expected > 0:
                            return expected

            # Tertiary path: top-level generator conv
            for attr in ("conv_in", "input_proj"):
                conv = getattr(gen, attr, None)
                if conv is not None and hasattr(conv, "weight"):
                    expected = int(conv.weight.shape[1])
                    if expected > 0:
                        return expected

            # Quaternary path: UNet encoder first block (for KSpaceColdDiffusionGenerator)
            # The first encoder block may contain the 1x1 adjustment conv that expects certain channels
            if hasattr(gen, "backbone") and hasattr(gen.backbone, "backbone"):
                # FourierBridgeNetwork wraps a UNet
                unet = gen.backbone.backbone
                if hasattr(unet, "encoder") and len(unet.encoder) > 0:
                    # First encoder block
                    first_encoder = unet.encoder[0]
                    # Look for any conv layer that shows input channel requirements
                    if hasattr(first_encoder, "double_conv"):
                        double_conv = first_encoder.double_conv
                        if hasattr(double_conv, "conv1") and hasattr(double_conv.conv1, "weight"):
                            expected = int(double_conv.conv1.weight.shape[1])
                            if expected > 0:
                                return expected
                        elif hasattr(double_conv, "0") and hasattr(double_conv[0], "weight"):
                            expected = int(double_conv[0].weight.shape[1])
                            if expected > 0:
                                return expected
                    elif hasattr(first_encoder, "0"):
                        # Sequential first layer
                        layer0 = first_encoder[0]
                        if hasattr(layer0, "weight"):
                            expected = int(layer0.weight.shape[1])
                            if expected > 0:
                                return expected

            # Fallback: Check config.model.in_channels (Single Source of Truth)
            # This ensures validation uses the same channel count as training
            if hasattr(self, "config") and hasattr(self.config, "model"):
                if hasattr(self.config.model, "in_channels"):
                    config_in_channels = int(self.config.model.in_channels)
                    if config_in_channels > 0:
                        return config_in_channels

            return None
        except Exception as e:
            if hasattr(self, "logging_service"):
                self.logging_service.log_debug(f"Could not detect expected input channels: {e}")
            return None

    def apply_kspace_normalization(
        self: "BaseTrainingStrategy",
        input_batch: torch.Tensor | None,
        target_batch: torch.Tensor,
        current_step: int = 0,
    ) -> tuple[torch.Tensor | None, torch.Tensor, Any]:
        """Apply robust k-space normalization."""
        # Fallback path: only reached when the dataloader did NOT publish a
        # ``kspace_scale`` (normally KSpaceNormalizationTransform does). Resolve
        # from the SSOT so the scale matches what the transform would have
        # produced -- this used to read ``normalization_kwargs`` (the IMAGE
        # normalization block, a different percentile) and never applied
        # ``log_scaling`` (issue #572).
        if not hasattr(self, "kspace_normalizer"):
            self.kspace_normalizer = KSpaceNormalizationSpec.from_data_config(self.config.data)
            # Reaching this function means a caller decided the batch needs
            # normalizing (it read `enable_kspace_normalization` itself). A spec
            # that resolves DISABLED here therefore means the two readers of the
            # same declaration disagree -- and `normalize()` is a silent no-op
            # when disabled, so the disagreement would return the raw batch with
            # a unit scale while reporting success. That is exactly how
            # experiment_11_attention_none trained on raw k-space: this resolver
            # read flat pre-decomposition names that no schema still carries, so
            # it answered False while the caller read the block and said True.
            if not self.kspace_normalizer.enabled:
                raise RuntimeError(
                    "[kspace-norm] apply_kspace_normalization was called, but "
                    "KSpaceNormalizationSpec.from_data_config resolved "
                    "enabled=False. The caller and the resolver disagree about "
                    "data.processing.enable_kspace_normalization; normalizing "
                    "would be a silent no-op returning the RAW batch and a unit "
                    "scale. Fix the resolver rather than letting the model train "
                    "on un-normalized k-space (CLAUDE.md #3)."
                )

        scale = None
        try:
            if input_batch is not None:
                input_batch, scale = self.kspace_normalizer.normalize(
                    input_batch, channel_dim=1, reference="input"
                )
                target_batch, _ = self.kspace_normalizer.normalize(
                    target_batch, scale=scale, channel_dim=1, reference="target"
                )
            else:
                if getattr(self, "logging_service", None) is not None:
                    self.logging_service.log_warning(
                        "apply_kspace_normalization: input_batch is None; "
                        "computing scale from target_batch"
                    )
                target_batch, scale = self.kspace_normalizer.normalize(
                    target_batch, channel_dim=1, reference="target"
                )
                input_batch = None

        except Exception as e:
            # CLAUDE.md #3/#10: k-space normalization is correctness-critical.
            # The old code swallowed any failure and returned the ORIGINAL
            # un-normalized tensors (scale=None), and its only warning was
            # gated on ``_strategy_logger`` — an attribute never set anywhere
            # in the strategies tree, so the failure was fully silent. Surface
            # it instead of training on un-normalized k-space.
            if getattr(self, "logging_service", None) is not None:
                self.logging_service.log_error(
                    f"[Step {current_step}] k-space normalization failed: {e}"
                )
            raise

        return input_batch, target_batch, scale

    def generate_and_process_mask(
        self: "BaseTrainingStrategy",
        batch_size: int,
        timesteps: torch.Tensor,
        target_shape: tuple[int, ...],
        current_step: int = 0,
        batch_data: Any = None,
        acquired: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate and process acceleration mask for cold diffusion.

        ``acquired`` (``[B, N]``, the process's ``acquired_lines``) counts each
        rung's R over the lines each sample acquired, as ``q_sample`` does in
        training (#2160).
        """
        mask = read_batch_field(batch_data, "mask", "acceleration_mask")

        # [FIX] Handle 5D mask from dataloader (B, 1, H, W, D) → (B*D, 1, H, W)
        if mask is not None and mask.dim() == 5:
            b, c, h, w, d = mask.shape
            # Flatten: permute (B, C, H, W, D) → (B, D, C, H, W) → reshape to (B*D, C, H, W)
            mask = mask.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
            logger.debug(f"[MASK] Flattened 5D mask to {mask.shape}")

        if mask is None:
            # Detect spatial dimensions based on target_shape
            # For 4D (B, C, H, W): use last two
            # For 5D (B, C, H, W, D): use middle two (assuming 2D slice processing)
            if len(target_shape) == 5:
                image_shape = (target_shape[2], target_shape[3])
            else:
                image_shape = (target_shape[-2], target_shape[-1])

            pattern = None  # Could default from config

            gen = getattr(self, "generator_model", None)
            process = getattr(getattr(gen, "module", gen), "kspace_process", None)
            if acquired is not None and process is not None:
                if not isinstance(timesteps, torch.Tensor) or timesteps.dim() == 0:
                    timesteps = torch.full((batch_size,), int(timesteps), dtype=torch.long)
                mask = process.cascade_batch_masks(
                    timesteps, image_shape, acquired.device, acquired=acquired
                )
            else:
                mask = self.mask_generator.generate_batch_masks(
                    batch_size=batch_size,
                    timesteps=timesteps,
                    image_shape=image_shape,
                    pattern=pattern,
                )

            # Logging, on a real step only: validation passes ``current_step=0``,
            # which satisfies the modulo on every call and made this log (and
            # its ``mask.sum().item()``) a per-batch sync.
            if (
                current_step > 0
                and hasattr(self, "_cached_log_interval")
                and current_step % self._cached_log_interval == 0
            ):
                try:
                    sampled_points = mask.sum().item()
                    total_points = mask.numel()
                    calc_accel = total_points / (sampled_points + 1e-6)

                    active_pattern = pattern or self.mask_generator.default_pattern
                    if hasattr(
                        self, "logging_service"
                    ) and self.logging_service.logger.isEnabledFor(logging.INFO):
                        self.logging_service.log_info(
                            f"🧊 Cold Diff Sampling [Step {current_step}] | Mask Pattern: "
                            f"{active_pattern} | Timesteps: [{timesteps.min().item()} - "
                            f"{timesteps.max().item()}] | Eff. Accel: {calc_accel:.2f}x"
                        )
                except Exception as _exc:
                    logger.debug("Suppressed exception: %s", _exc)

        mask = mask.to(self.device, non_blocking=True).float()

        # The diffusion state holds the target contrast alone; a source contrast
        # arrives as the generator's reference and is never masked (#2452).
        C_total = target_shape[1]
        if mask.shape[1] != C_total:
            mask = self.mask_generator.expand_mask_to_channels(mask, C_total)

        # Saturation check. Gate on the LIVE iteration (loop_state seam): the
        # old ``self.env.step`` was a frozen 0, so ``0 in [0, 1, 2]`` was always
        # true and this DEBUG warning fired on every step (pitfall #16).
        if (
            hasattr(self, "logging_service")
            and self.logging_service.logger.isEnabledFor(logging.DEBUG)
            and resolve_loop_iteration(self) in [0, 1, 2]
        ):
            mask_fraction = mask.mean().item()
            mask_sat_threshold = (
                self.config.training.mask_saturation_threshold
                if hasattr(self.config, "training")
                and hasattr(self.config.training, "mask_saturation_threshold")
                and self.config.training.mask_saturation_threshold is not None
                else 0.95
            )
            if mask_fraction > mask_sat_threshold:
                self.logging_service.logger.warning(
                    "  ⚠️ MASK IS NEARLY ALL ONES! No degradation being applied!"
                )

        return mask
