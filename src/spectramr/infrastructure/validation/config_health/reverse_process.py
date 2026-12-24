"""Backbone DC, cold acquisition conditioning, reverse sampling."""

from spectramr.config.schemas.physics import DEFAULT_DC_METHOD  # noqa: I001
from spectramr.config.settings import TrainingSettings
from spectramr.config.schemas.child_node import child_type
from spectramr.infrastructure.physics.dc_settings import resolve_effective_dc
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class ReverseProcessHealthChecks:
    """Backbone DC, cold acquisition conditioning, reverse sampling."""

    def check_backbone_owns_dc(self, config: TrainingSettings) -> HealthCheckResult:
        """A cold-diffusion backbone with built-in hard DC takes ``dc_method: hard`` only.

        ``swin_diff_rec`` / ``diff_varnet`` (and their KAN variants) pin the measured
        bins inside the backbone, so a generator DC layer on top acts a second time and
        any other method is overridden by the pin. The generator refuses it at build;
        this reports it at audit, before a job is queued.
        """
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        name = "backbone_owns_dc"
        model = getattr(config, "model", None)
        backbone = str(child_type(getattr(model, "model_kwargs", None) or {}, "backbone", ""))
        if backbone not in KSpaceColdDiffusionGenerator._IMAGE_DOMAIN_DC_BACKBONES:
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message="backbone has no built-in DC.",
                severity="info",
            )
        resolved = resolve_effective_dc(config)
        if not resolved.enabled or resolved.method == "hard":
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message=f"{backbone} owns DC; dc_method={resolved.method!r}.",
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name=name,
            message=(
                f"backbone_type={backbone!r} runs its own hard data consistency, so "
                f"dc_method={resolved.method!r} cannot apply: the backbone pins the measured bins "
                "first and a generator DC layer would act a second time. Declare dc_method: hard."
            ),
            severity="error",
            yaml_keys=["physics.data_consistency.method", "model.model_kwargs.dc_method"],
        )

    def check_cold_diffusion_acquisition_conditioning_inert(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """The cold-diffusion path conditions on ``contrast_idx`` only.

        ``acquisition_params`` (TR/TE/TI/FA) and ``bloch_grounded`` are consumed by the
        other strategies' acquisition encoders; the k-space cold-diffusion generator never
        builds one, so declaring either on a cold arm is an advertised knob nothing reads.
        """
        name = "cold_diffusion_acquisition_conditioning_inert"
        model = getattr(config, "model", None)
        if getattr(model, "model_type", None) != "kspace_cold_diffusion":
            return HealthCheckResult(
                passed=True, check_name=name, message="not a cold-diffusion arm.", severity="info"
            )
        mc = getattr(getattr(config, "data", None), "multi_contrast", None)
        inert = []
        if mc is not None and getattr(mc, "acquisition_params", None):
            inert.append("data.multi_contrast.acquisition_params")
        if mc is not None and getattr(mc, "bloch_grounded", False):
            inert.append("data.multi_contrast.bloch_grounded")
        if not inert:
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message="no acquisition conditioning declared.",
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name=name,
            message=(
                f"{inert} declared on a kspace_cold_diffusion arm, whose generator conditions on "
                "contrast_idx only and never builds an acquisition encoder: the knob(s) would be inert."
            ),
            severity="error",
            category="silent_fallback",
            yaml_keys=inert,
            fix_hint="Remove the key(s), or use a strategy that consumes acquisition conditioning.",
        )

    def check_reverse_sampling_declaration(self, config: TrainingSettings) -> HealthCheckResult:
        """The cold-MRI reverse-loop knobs are legal together, checked at load.

        The generator validates the same pair at construction, which only the
        ``--probe`` tier reaches; without this a misdeclared arm audits clean and
        raises when the model is built. Both checks call the sampler's own
        validators, so the audit and the build cannot disagree.
        """
        name = "reverse_sampling_declaration"
        model = getattr(config, "model", None)
        kwargs = getattr(model, "model_kwargs", None) or {}
        if str(getattr(model, "model_type", "")) != "kspace_cold_diffusion":
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message="not a kspace_cold_diffusion arm.",
                severity="info",
            )
        from spectramr.models.blocks.timestep_embedding import validate_timestep_scale  # noqa: I001
        from spectramr.infrastructure.validation.reverse_override import reverse_process_defect
        from spectramr.models.diffusion.kspace_process import VALID_REVERSE_MODES
        from spectramr.infrastructure.physics.data_consistency import canonical_dc_method
        from spectramr.models.diffusion.reverse_integrity import validate_integrity_check
        from spectramr.models.diffusion.reverse_physics_constants import REVERSE_PHYSICS_KEYS
        from spectramr.models.diffusion.reverse_physics import resolve_reverse_physics_kwargs
        from spectramr.models.diffusion.reverse_freeze import validate_freeze_from_acceleration
        from spectramr.models.diffusion.reverse_refine import validate_refine_alpha

        mode = str(kwargs.get("reverse_sampling_mode", "additive"))
        try:
            if mode not in VALID_REVERSE_MODES:
                raise ValueError(
                    f"Unknown reverse_sampling_mode {mode!r}. Valid: {sorted(VALID_REVERSE_MODES)}."
                )
            validate_refine_alpha(mode, kwargs.get("reverse_refine_alpha"))
            validate_freeze_from_acceleration(mode, kwargs.get("reverse_freeze_from_acceleration"))
            validate_integrity_check(kwargs.get("reverse_integrity_check"))
            # The generator validates the scale only at build, which the no-probe tier never reaches (#2469).
            if "timestep_embedding_scale" in kwargs:
                validate_timestep_scale(str(kwargs["timestep_embedding_scale"]))
            # The method the generator receives: physics.data_consistency, else model_kwargs.
            dc_method = resolve_effective_dc(config).values.get("dc_method", DEFAULT_DC_METHOD)
            resolve_reverse_physics_kwargs(mode, canonical_dc_method(dc_method), kwargs)
            defect = reverse_process_defect(config, mode)
            if defect is not None:
                raise ValueError(defect)
        except ValueError as exc:
            return HealthCheckResult(
                passed=False,
                check_name=name,
                message=str(exc),
                severity="error",
                yaml_keys=[
                    "model.model_kwargs.reverse_sampling_mode",
                    "model.model_kwargs.reverse_refine_alpha",
                    "model.model_kwargs.reverse_freeze_from_acceleration",
                    "model.model_kwargs.reverse_integrity_check",
                    "model.model_kwargs.timestep_embedding_scale",
                    "model.model_kwargs.dc_method",
                    *(f"model.model_kwargs.{key}" for key in REVERSE_PHYSICS_KEYS.values()),
                ],
            )
        return HealthCheckResult(
            passed=True,
            check_name=name,
            message=f"reverse_sampling_mode={mode!r}.",
            severity="info",
        )
