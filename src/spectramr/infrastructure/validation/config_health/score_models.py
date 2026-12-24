"""DDS/ambient score model, operator posterior, score SDE."""

from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class ScoreModelHealthChecks:
    """DDS/ambient score model, operator posterior, score SDE."""

    def check_dds_requires_score_model(self, config: "TrainingSettings") -> HealthCheckResult:  # noqa: F821
        """DDS is a score-model posterior sampler — guard against misuse (step 2).

        ``inference_sampler: dds`` resolves to ``DDSReconSampler``, which needs a
        score / eps-prediction diffusion model exposing ``_model_forward`` and a
        variance schedule (``alphas_cumprod`` / ``sqrt_alphas_cumprod``). Cold
        diffusion (``kspace_cold_diffusion``) has neither, and non-diffusion
        paradigms are not posterior-sampleable at all — selecting ``dds`` there
        fails loud at runtime, so reject it at config time (pitfalls #15/#16).
        """
        check_name = "dds_requires_score_model"
        training = getattr(config, "training", None)
        diffusion = getattr(training, "diffusion", None)
        sampler = getattr(diffusion, "inference_sampler", None) or getattr(
            diffusion, "sampler", None
        )
        posterior_samplers = {"dds", "dynamic_dps"}
        if not (isinstance(sampler, str) and sampler.lower() in posterior_samplers):
            return HealthCheckResult(
                True,
                check_name,
                "inference_sampler is not a score-model posterior sampler "
                "(dds / dynamic_dps) — guard not applicable.",
                "info",
            )
        training_mode = self._paradigm(config)
        model_type = str(getattr(getattr(config, "model", None), "model_type", "") or "").lower()
        # Score/eps-prediction paradigm: the DDPM-style 'diffusion' mode, or any
        # model that names itself a score model. Cold diffusion is explicitly NOT
        # score-based (deterministic degradation, no eps + alphas_cumprod).
        is_score = (
            (
                training_mode in {"diffusion", "edm", "score_field_tomography"}
                or "score" in model_type
            )
            and "cold" not in training_mode
            and "cold" not in model_type
        )
        if is_score:
            return HealthCheckResult(
                True,
                check_name,
                f"inference_sampler={sampler.lower()!r} on a score paradigm "
                f"(training_mode={training_mode!r}, model={model_type!r}).",
                "info",
                category="sampler_model_compat",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"inference_sampler={sampler.lower()!r} requires a score/eps-prediction "
                f"diffusion model (exposing _model_forward + alphas_cumprod), but "
                f"training_mode={training_mode!r} / model={model_type!r} is not "
                f"score-based. dds/dynamic_dps are posterior samplers for score "
                f"models; cold diffusion and non-diffusion paradigms cannot run them "
                f"(the sampler fails loud at runtime)."
            ),
            "error",
            category="sampler_model_compat",
            yaml_keys=[
                "training.diffusion.inference_sampler",
                "training.training_mode",
                "model.model_type",
            ],
            fix_hint=(
                "Use a score-based diffusion arm (training_mode: diffusion with a "
                "score_based_diffusion model), or pick a sampler compatible with the "
                "paradigm (e.g. cold_mri for kspace_cold_diffusion)."
            ),
        )

    def check_score_sde_declaration(self, config: "TrainingSettings") -> HealthCheckResult:  # noqa: F821
        """A score generator's declared SDE must be one the score-SDE engine can build and run.

        Applies the engine's own rules (``score_sde_config``) at load time, so an unknown
        ``sde_type``, sigmas without one, an incomplete schedule or an unregistered DC sampler
        fail the audit instead of the model build. A score-prior backbone (``score_mri``) is
        held to the rung-scored engine's rules instead.
        """
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.infrastructure.training.strategies.score_sde_config import (
            declared_sde,
            is_score_prior_arm,
            validate_score_prior_config,
            validate_score_sde_config,
        )

        check_name = "score_sde_declaration"
        keys = [
            "model.model_kwargs.sde_type",
            "model.model_kwargs.sigma_min",
            "model.model_kwargs.sigma_max",
            "physics.data_consistency.method",
            "undersampling.mask_types",
        ]
        try:
            if is_score_prior_arm(config):
                validate_score_prior_config(config)
                return HealthCheckResult(
                    True, check_name, "The score prior builds on the rung-scored engine.", "info"
                )
            sde, _, _ = declared_sde(config)
            if sde is None:
                return HealthCheckResult(
                    True, check_name, "No sde_type declared; guard not applicable.", "info"
                )
            validate_score_sde_config(config)
        except ConfigurationError as exc:
            return HealthCheckResult(
                False,
                check_name,
                str(exc),
                "error",
                category="score_sde_declaration",
                yaml_keys=keys,
                fix_hint=(
                    "Declare sde_type: vesde with 0 < sigma_min < sigma_max and "
                    "physics.data_consistency.method: pc_sampler_consistency, or drop all three."
                ),
            )
        return HealthCheckResult(
            True, check_name, f"sde_type={sde!r} builds on the score-SDE engine.", "info"
        )

    def check_ambient_requires_score_model(self, config: "TrainingSettings") -> HealthCheckResult:  # noqa: F821
        """Ambient Diffusion needs a score/eps model + k-space input.

        AmbientDiffusionStrategy runs the diffusion forward (eps → x₀ via
        ``_predict_start_from_noise``) on the Λ zero-filled measurement, so it
        requires a score/eps-prediction generator and k-space input (the held-out
        Θ consistency is a k-space residual). A non-diffusion model or image-only
        input fails loud at runtime — reject it at config time (pitfalls #15/#16).
        """
        check_name = "ambient_requires_score_model"
        training = getattr(config, "training", None)
        strategy_class = str(getattr(training, "strategy_class", "") or "")
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_key

        training_mode = declared_strategy_key(config)
        is_ambient = (
            getattr(training, "ambient", None) is not None
            or strategy_class.endswith("ambient_diffusion_strategy.AmbientDiffusionStrategy")
            or training_mode == "ambient_diffusion"
        )
        if not is_ambient:
            return HealthCheckResult(
                True,
                check_name,
                "Not an Ambient Diffusion arm — not applicable.",
                "info",
            )
        model_type = str(getattr(getattr(config, "model", None), "model_type", "") or "").lower()
        input_domain = str(getattr(training, "input_domain", "") or "").lower()
        dataset_type = str(getattr(getattr(config, "data", None), "dataset_type", "") or "").lower()
        is_score = ("score" in model_type or "diffusion" in model_type) and "cold" not in model_type
        has_kspace = "kspace" in input_domain or "kspace" in dataset_type
        if is_score and has_kspace:
            return HealthCheckResult(
                True,
                check_name,
                f"Ambient arm uses a score/diffusion model ({model_type!r}) on k-space input.",
                "info",
                category="ambient_diffusion",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"Ambient Diffusion requires a score/eps diffusion model + k-space "
                f"input, but model={model_type!r}, input_domain={input_domain!r}, "
                f"dataset_type={dataset_type!r}. The eps→x₀ path and held-out Θ "
                "k-space consistency cannot run otherwise."
            ),
            "error",
            category="ambient_diffusion",
            yaml_keys=[
                "model.model_type",
                "training.input_domain",
                "data.dataset_type",
            ],
            fix_hint=(
                "Use a score_based_diffusion model with dataset_type=kspace / input_domain=kspace."
            ),
        )

    def check_operator_posterior_requires_complex(
        self,
        config: "TrainingSettings",  # noqa: F821
    ) -> HealthCheckResult:
        """T3 operator posterior is only identifiable on complex k-space.

        A calibrated posterior over the BCH operator (``operator_id.operator_posterior:
        laplace``) is meaningful only when the operator is identifiable — which
        requires complex multi-coil k-space (Ahmed–Recht–Romberg bilinear
        identifiability). On single-contrast magnitude data the operator is
        non-identifiable and the posterior is uninformative; reject it at config
        time so the knob is not an over-claim (pitfalls #15/#19).
        """  # noqa: RUF002
        check_name = "operator_posterior_requires_complex"
        training = getattr(config, "training", None)
        op = getattr(training, "operator_id", None)
        posterior = str(getattr(op, "operator_posterior", "none") or "none").lower()
        if posterior == "none":
            return HealthCheckResult(
                True,
                check_name,
                "operator_posterior is 'none' — point estimate, not applicable.",
                "info",
            )
        input_domain = str(getattr(training, "input_domain", "") or "").lower()
        dataset_type = str(getattr(getattr(config, "data", None), "dataset_type", "") or "").lower()
        has_kspace = "kspace" in input_domain or "kspace" in dataset_type
        if has_kspace:
            return HealthCheckResult(
                True,
                check_name,
                f"operator_posterior='{posterior}' on complex k-space input — identifiable.",
                "info",
                category="operator_id",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"operator_id.operator_posterior='{posterior}' requires complex "
                f"multi-coil k-space (Ahmed–Recht–Romberg identifiability), but "  # noqa: RUF001
                f"input_domain={input_domain!r} / dataset_type={dataset_type!r} is "
                "not k-space. On magnitude data the operator is non-identifiable "
                "and the posterior is uninformative (an over-claim)."
            ),
            "error",
            category="operator_id",
            yaml_keys=[
                "training.operator_id.operator_posterior",
                "training.input_domain",
                "data.dataset_type",
            ],
            fix_hint=(
                "Use complex k-space input (dataset_type/input_domain=kspace), or "
                "set operator_id.operator_posterior='none' for the point estimate."
            ),
        )
