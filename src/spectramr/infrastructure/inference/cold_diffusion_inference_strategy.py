"""Cold Diffusion Inference Strategy

Predict for k-space cold diffusion. The reverse process is the generator's own
``sample()``, reached through the same chunked call validation makes
(:func:`~spectramr.models.diffusion.reverse_path.sample_reverse_path`), so a
validation metric describes what predict returns (#2067). This strategy owns
only what precedes and follows that call: the inverse of the loader's k-space
normalization, and the coil maps the backbone is conditioned on.
"""

import logging
from typing import Any

import torch
from torch import nn

from spectramr.config.schemas.enums import TrainingModeTypes
from spectramr.config.schemas.training.base import resolve_cold_degradation
from spectramr.config.schemas.validation import ValidationLoaderConfigSchema
from spectramr.core.acquired_lines import acquired_lines
from spectramr.core.module_utils import unwrap_model
from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.calibration_core import estimate_conditioning_smaps
from spectramr.infrastructure.physics.coil_basis import whiten_coils
from spectramr.models.diffusion.acquired_line_budget import lines_to_plane
from spectramr.models.diffusion.reverse_path import (
    resolve_reverse_steps,
    sample_reverse_path,
    takes_coil_maps,
)

from .base_inference_strategy import BaseInferenceStrategy

logger = logging.getLogger(__name__)

#: DC methods whose reverse-loop projection pins the observed bins exactly, so
#: the predict-time hard projection would be a second, identical application.
_PINNING_DC_METHODS = frozenset({"hard"})


def _section(config: dict[str, Any], *path: str) -> Any:
    node: Any = config
    for key in path:
        node = node.get(key) if isinstance(node, dict) else None
    return node


class ColdDiffusionInferenceStrategy(BaseInferenceStrategy):
    """Inference strategy for k-space cold diffusion: one call into ``generator.sample()``."""

    #: The loader normalises; :meth:`denormalize_kspace` inverts it with the batch's scale.
    owns_kspace_normalization: bool = True
    #: :meth:`run_inference` maps a whitened arm's output back to raw coils (``coil_unwhitener``).
    unwhitens_coils: bool = True

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        config: dict[str, Any] | None = None,
        *,
        output_domain: str | None = None,
    ):
        """Resolve the horizon and validate the declared degradation.

        Args:
            model: The trained generator, possibly DDP-wrapped.
            device: Device the input is moved to.
            config: The run config as a dict.
        """
        super().__init__(model, device, config, output_domain=output_domain)

        self.diffusion_config = self.config.get("diffusion") or {}
        if not self.diffusion_config and "training" in self.config:
            training_cfg = self.config["training"]
            if isinstance(training_cfg, dict):
                self.diffusion_config = training_cfg.get("diffusion") or {}

        self._horizon = self._resolve_horizon()
        # The val chain whitened the input; the output is unwhitened with the batch's Sigma^{1/2}.
        whitening = _section(self.config, "data", "coils", "whitening")
        self.coils_whitened = bool(isinstance(whitening, dict) and whitening.get("enabled"))
        # The generator's sample() implements only k-space masking. An
        # advertised-but-unimplemented degradation must raise (pitfall #15).
        self.degradation_type = resolve_cold_degradation(self.diffusion_config.get("degradation"))
        if self.degradation_type != "kspace_mask":
            raise ValueError(
                "ColdDiffusionInferenceStrategy only implements the "
                f"'kspace_mask' degradation; got {self.degradation_type!r}. "
                "Remove the 'degradation' key or implement the schedule."
            )
        # Warned once here, not per call (A9/C7): sigma>0 changes the score
        # distribution, so a conformal trust calibration fitted at another sigma
        # or seed is not exchangeable with these reconstructions.
        generator = unwrap_model(self.model)
        sigma = float(getattr(generator, "sampler_sigma", 0.0) or 0.0)
        if sigma > 0:
            logger.warning(
                "sampler_sigma=%.4g > 0: reconstructions carry seeded reverse-step "
                "noise (sampler_seed=%s). Conformal trust calibrations fitted at a "
                "different sigma/seed are not exchangeable with these outputs — "
                "recalibrate before reusing any trust certificate.",
                sigma,
                getattr(generator, "sampler_seed", None),
            )

    def _resolve_horizon(self) -> int | None:
        """The trained model's own horizon, checked against the configured one.

        Returns ``None`` when neither is known; :attr:`num_timesteps` raises on
        use rather than assuming DDPM's 1000 steps for a 29-rung model.
        """
        model_t = getattr(unwrap_model(self.model), "num_timesteps", None)
        config_t = self.diffusion_config.get("timesteps")
        model_t = model_t if isinstance(model_t, int) else None
        if model_t is not None and config_t is not None and int(config_t) != model_t:
            raise ValueError(
                f"The model was built with num_timesteps={model_t} but the config "
                f"declares training.diffusion.timesteps={config_t}; inference would "
                "walk a different ladder than training did."
            )
        return model_t if model_t is not None else (int(config_t) if config_t else None)

    @property
    def num_timesteps(self) -> int:
        """The diffusion horizon T the reverse loop walks."""
        if self._horizon is None:
            raise ValueError(
                "ColdDiffusionInferenceStrategy has no diffusion horizon: the model "
                "carries no num_timesteps and the config no training.diffusion.timesteps."
            )
        return self._horizon

    @property
    def sampling_steps(self) -> int | None:
        """Reverse steps, resolved by the rule validation uses; ``None`` = the generator's own."""
        return resolve_reverse_steps(
            _section(self.config, "validation", "sampling", "steps"),
            self.diffusion_config.get("sampling_steps"),
            self.num_timesteps,
        )

    @property
    def chunk_size(self) -> int:
        """Rows per ``sample()`` call: ``validation.loader.chunk_size``, as validation reads it."""
        declared = _section(self.config, "validation", "loader", "chunk_size")
        if declared is None:
            return int(ValidationLoaderConfigSchema.model_fields["chunk_size"].default)
        return int(declared)

    @property
    def rung_process(self) -> Any:
        """The generator's forward process, which owns the rung masks (``None`` without one)."""
        return getattr(unwrap_model(self.model), "kspace_process", None)

    @property
    def acquisition_line_dim(self) -> int | None:
        """The plane dim the acquired lines are read along (-2 / -1), or ``None`` without one.

        The mask's line axis for a line family. A 2-D grid family (``budgets_bins``) counts R
        over acquired bins, which predict reads as the declared phase-encode axis's lines.
        """
        process = self.rung_process
        dim = getattr(process, "line_dim", None)
        if dim is None and getattr(process, "budgets_bins", False):
            return getattr(process, "phase_encode_axis", None)
        return dim

    def _acquired_support(self, measured_lines: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        """The support ``sample()`` budgets over: the lines, or ``[B, H * W]`` bins for a grid family.

        Training reads the bins off the target (``acquired_bins_of``); a partial phase FOV
        acquires every bin of its acquired lines, so the bins are the lines' plane.
        """
        if not getattr(self.rung_process, "budgets_bins", False):
            return measured_lines
        plane = lines_to_plane(measured_lines.bool(), shape, self.acquisition_line_dim)
        return plane.reshape(plane.shape[0], -1) > 0

    def _check_measured_lines(self, measured_lines: torch.Tensor, measurement: torch.Tensor) -> None:
        """The declared support must fit the plane and contain every line the input carries.

        Raises:
            ValueError: no line axis, a wrong shape, or a nonzero input line outside the support.
        """
        dim = self.acquisition_line_dim
        if dim is None:
            raise ValueError(
                "measured_lines was passed but this arm's forward process has no line axis "
                "(kspace_process.line_dim is None); nothing would read it."
            )
        expected = (measurement.shape[0], measurement.shape[dim])
        if tuple(measured_lines.shape) != expected:
            raise ValueError(
                f"measured_lines has shape {tuple(measured_lines.shape)}; the input has "
                f"{expected[1]} lines along dim {dim} for {expected[0]} rows, expected {expected}."
            )
        outside = acquired_lines(measurement, dim) & ~measured_lines.to(measurement.device).bool()
        if bool(outside.any()):
            rows = sorted({int(r) for r in outside.any(dim=-1).nonzero().flatten().tolist()})
            lines = sorted({int(c) for c in outside.any(dim=0).nonzero().flatten().tolist()})
            raise ValueError(
                f"the input carries data on lines {lines[:8]} (rows {rows[:8]}) outside the "
                "declared acquired support (ISMRMRD kspace_encoding_step_1). The header does "
                "not describe this input, or reads maximum as a count (M4Raw); check with "
                "scripts/physics/measure_phase_encode_axis.py."
            )

    @property
    def training_mode(self) -> TrainingModeTypes:
        """The paradigm this strategy serves."""
        return TrainingModeTypes.DIFFUSION

    @property
    def kspace_norm(self) -> KSpaceNormalizationSpec:
        """The arm's k-space spec, read off its :class:`NormalizationPlan`, as the loader's is."""
        spec = getattr(self, "_kspace_norm", None)
        if spec is None:
            spec = NormalizationPlan.from_config(self.config).kspace
            self._kspace_norm = spec
        return spec

    def denormalize_kspace(self, output_tensor: torch.Tensor) -> torch.Tensor:
        """Undo the loader's normalization with the scale :meth:`preprocess_input` recorded."""
        scale = getattr(self, "_last_scale", None)
        if scale is None:
            return output_tensor
        return self.kspace_norm.denormalize(output_tensor, scale, channel_dim=1)

    def preprocess_input(
        self, input_tensor: torch.Tensor, kspace_scale: torch.Tensor | None = None, **kwargs
    ) -> torch.Tensor:
        """Take the loader-normalized input as it is and record the scale the loader divided by.

        The val chain already normalized ``input_tensor`` exactly as training did; normalizing it
        again here would be a second, lossy pass under ``log_scaling``.

        Args:
            input_tensor: Loader-normalized k-space ``[B, C, H, W]``.
            kspace_scale: ``[B]`` (or ``[1]``) batch ``kspace_scale``, which :meth:`run_inference`
                inverts on the output.

        Raises:
            ValueError: k-space normalization is declared and no ``kspace_scale`` is given.
        """
        input_tensor = input_tensor.to(self.device).detach()
        self._last_scale = None
        if self.kspace_norm.enabled:
            if kspace_scale is None:
                raise ValueError(
                    "data.processing declares k-space normalization, so the input is in units of "
                    "the loader's scale; pass the batch's kspace_scale to invert it on the output."
                )
            self._last_scale = kspace_scale.to(self.device).reshape(
                -1, *([1] * (input_tensor.dim() - 1))
            )
        return input_tensor

    def _measurement_noise_sigma(self, measurement: torch.Tensor) -> torch.Tensor | None:
        """``[B]`` noise std for a sigma-supplying ``noise_sigma_source``, as training derives it.

        The scale is the loader's, as :meth:`preprocess_input` recorded it; with normalization off
        the k-space stays in raw units and the scale is 1. The level itself comes from
        ``coil_basis.measurement_noise_sigma``, the owner training also calls.
        """
        from spectramr.infrastructure.physics import coil_basis
        from spectramr.infrastructure.physics.dc_settings import noise_sigma_source

        source = noise_sigma_source(self.config)
        if not coil_basis.supplies_noise_sigma(source):
            return None

        batch = measurement.shape[0]
        if not self.kspace_norm.enabled:
            scale = torch.ones(batch, device=measurement.device)
        else:
            # preprocess_input overwrites the scale on every batch; denormalize_kspace reads it after.
            scale = getattr(self, "_last_scale", None)
            if scale is None:
                raise ValueError(
                    f"noise_sigma_source is {source!r} and k-space normalization is on, but "
                    "no normalization scale was recorded for this batch; preprocess_input "
                    "must record the batch's kspace_scale before sampling."
                )
        if scale.numel() == 1:
            scale = scale.reshape(-1).expand(batch)
        elif scale.numel() == batch:
            scale = scale.reshape(-1)
        else:
            raise ValueError(
                f"the last normalization scale has {scale.numel()} entries for a batch of {batch}; "
                "preprocess_input must record this batch's kspace_scale before sampling."
            )
        coils = coil_basis.declared_coil_count(measurement, unwrap_model(self.model).out_channels)
        dataset_type = (self.config.get("data") or {}).get("dataset_type")
        return coil_basis.measurement_noise_sigma(source, scale, coils, dataset_type).to(measurement.device)

    def _estimate_smaps(self, measurement: torch.Tensor) -> torch.Tensor:
        """Image-domain coil maps from the measurement, in the measurement's layout.

        Calibrated as training and validation are, from the declared ``calibration_region``
        of the measurement through the configured estimation method. Predict has only the
        undersampled input, so under ``full_input_acs`` the estimator's ACS confinement is what
        keeps the aliased periphery out of the maps.
        """
        smaps = estimate_conditioning_smaps(
            measurement,
            process=self.rung_process,
            config=self.config,
            log_scaled=self.kspace_norm.log_compressed,
        )
        if not torch.is_complex(measurement) and torch.is_complex(smaps):
            smaps = (
                torch.view_as_real(smaps)
                .permute(0, 1, 4, 2, 3)
                .reshape(smaps.shape[0], -1, *smaps.shape[2:])
            )
        return smaps

    def run_inference(self, input_tensor: torch.Tensor, **kwargs) -> torch.Tensor:
        """Reconstruct through ``generator.sample()``, the path validation scores.

        Args:
            input_tensor: Normalized measured k-space ``[B, C, H, W]``.
            **kwargs: ``mask`` (observed support; absent, ``sample()`` takes the
                arm's cascade mask at ``start_timestep`` or raises), ``start_timestep`` (the rung the input is degraded
                at; ``None`` starts at ``T - 1``), ``contrast_idx`` and
                ``reference`` (per-row conditioning), and ``measured_lines``
                (``[B, N]`` bool: the phase-encode lines the scan acquired, from
                its ISMRMRD encoding limits). The reverse rungs count R over
                them, as training did (#2572); omitted, they count over the full
                plane.
                ``coil_unwhitener`` (``[B, C, C]`` complex ``Sigma^{1/2}`` the val
                chain published) maps a whitened arm's output back to raw coils;
                required exactly when ``data.coils.whitening.enabled``.

        Raises:
            AttributeError: The model exposes no ``sample()``.
            ValueError: ``step_callback`` is passed; the reverse path has no
                per-step hook, and dropping a requested monitor in silence would
                report a trajectory that was never observed.
            TypeError: Any other keyword, which nothing on the path would read.
        """
        self.model.eval()
        if kwargs.pop("step_callback", None) is not None:
            raise ValueError(
                "step_callback is not supported: predict reconstructs through "
                "generator.sample(), which exposes no per-step hook (#2067)."
            )
        mask = kwargs.pop("mask", None)
        start_timestep = kwargs.pop("start_timestep", None)
        contrast_idx = kwargs.pop("contrast_idx", None)
        reference = kwargs.pop("reference", None)
        measured_lines = kwargs.pop("measured_lines", None)
        unwhitener = kwargs.pop("coil_unwhitener", None)
        if self.coils_whitened != (unwhitener is not None):
            raise ValueError(
                "data.coils.whitening.enabled is "
                f"{self.coils_whitened} but coil_unwhitener was "
                f"{'not ' if unwhitener is None else ''}given; predict returns raw coils only "
                "when the batch's Sigma^{1/2} reaches run_inference."
            )
        if kwargs:
            raise TypeError(
                f"ColdDiffusionInferenceStrategy.run_inference got {sorted(kwargs)}, "
                "which the reverse path does not read."
            )

        generator = unwrap_model(self.model)
        if not hasattr(generator, "sample"):
            raise AttributeError(
                f"{type(generator).__name__} exposes no sample(); cold-diffusion "
                "predict reconstructs through the generator's own reverse path."
            )
        if mask is not None:
            mask = mask.to(self.device)
        if measured_lines is not None:
            self._check_measured_lines(measured_lines, input_tensor)
            measured_lines = self._acquired_support(
                measured_lines.to(self.device), tuple(input_tensor.shape[-2:])
            )
        model_type = (self.config.get("model") or {}).get("model_type")
        smaps = self._estimate_smaps(input_tensor) if takes_coil_maps(model_type) else None

        noise_sigma = self._measurement_noise_sigma(input_tensor)
        with torch.no_grad():
            x0 = sample_reverse_path(
                generator,
                input_tensor,
                mask=mask,
                steps=self.sampling_steps,
                chunk_size=self.chunk_size,
                smaps=smaps,
                start_timestep=start_timestep,
                contrast_idx=contrast_idx,
                reference=reference,
                measured_lines=measured_lines,
                measurement_noise_sigma=noise_sigma,
            )

        # A hard-DC reverse loop given the mask pins those bins at every step, so
        # the predict-time projection in ``infer`` would apply the same pin twice.
        # Without a mask the loop pins the cascade's support, which is not the
        # declared one, so the projection is left to raise for its missing mask.
        physics = getattr(generator, "_reverse_physics", None)
        unconstrained = getattr(physics, "reverse_dc", None) == "unconstrained"
        if (
            mask is not None
            and not unconstrained
            and getattr(generator, "_dc_method", None) in _PINNING_DC_METHODS
        ):
            self.note_data_consistency_applied("ColdDiffusionInferenceStrategy.run_inference")

        # Full inverse: decompress the log1p before restoring the scale (#572), then the
        # whitening, which the chain applied in raw units before the normalisation.
        output = self.denormalize_kspace(x0)
        if unwhitener is None:
            return output
        return whiten_coils(output, unwhitener.to(output.device))

    def postprocess_output(self, output_tensor: torch.Tensor, **kwargs) -> torch.Tensor:
        """Return k-space unclamped; clamp image output to ``[0, 1]``."""
        if self.output_domain is None:
            raise ConfigurationError(
                "ColdDiffusionInferenceStrategy.postprocess_output needs output_domain "
                "(InferenceStrategyFactory.create(..., output_domain=infer_output_domain(config)))."
            )
        output_tensor = output_tensor.detach().cpu()
        if self.output_domain == "kspace":
            return output_tensor
        return torch.clamp(output_tensor, 0.0, 1.0)
