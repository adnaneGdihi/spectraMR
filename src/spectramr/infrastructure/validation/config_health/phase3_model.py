"""Phase-3 model constraints + contract declared."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class Phase3ModelHealthChecks:
    """Phase-3 model constraints + contract declared."""

    def check_phase3_model_constraints(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Tier-1 per-model cross-field checks for the Phase-3 models.

        Mirrors the constructor-time validation of the 12 re-implemented
        models (TODO/phase3_model_implementations_detailed.md §*.4) so an
        ill-formed ``model.model_kwargs`` fails at ~100 ms audit time instead
        of at model-build / forward time. Only the active ``model_type`` is
        examined; everything else is a single info pass.
        """
        results: list[HealthCheckResult] = []
        mt = getattr(config.model, "model_type", None)
        kw = dict(getattr(config.model, "model_kwargs", {}) or {})

        def err(msg: str, hint: str) -> None:
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="phase3_model_constraints",
                    message=f"[{mt}] {msg}",
                    severity="error",
                    yaml_keys=["model.model_kwargs"],
                    category="phase3_model_constraints",
                    fix_hint=hint,
                )
            )

        def warn(msg: str, hint: str) -> None:
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="phase3_model_constraints",
                    message=f"[{mt}] {msg}",
                    severity="warning",
                    yaml_keys=["model.model_kwargs"],
                    category="phase3_model_constraints",
                    fix_hint=hint,
                )
            )

        def _patch_side() -> int | None:
            ps = getattr(
                getattr(getattr(config, "data", None), "sampling", None),
                "patch_size",
                None,
            )
            if isinstance(ps, (list, tuple)) and ps:
                try:
                    return int(ps[0])
                except (TypeError, ValueError):
                    return None
            if isinstance(ps, int):
                return ps
            return None

        if mt == "glow":
            num_scales = int(kw.get("num_scales", 3))
            if num_scales < 1:
                err("num_scales must be >= 1", "Set model_kwargs.num_scales >= 1.")
            side = _patch_side()
            if side is not None and num_scales >= 1 and side % (2**num_scales) != 0:
                err(
                    f"patch side {side} not divisible by 2**num_scales (={2**num_scales})",
                    "Pad/crop data.sampling.patch_size to a multiple of 2**num_scales, or lower num_scales.",
                )
        elif mt == "equivariant_flow":
            order = int(kw.get("group_order", 8))
            hidden = kw.get("hidden_channels")
            if order < 1:
                err("group_order must be >= 1", "Set model_kwargs.group_order >= 1.")
            if hidden is not None and int(hidden) % order != 0:
                err(
                    f"hidden_channels ({hidden}) not divisible by group_order ({order})",
                    "Make hidden_channels a multiple of group_order.",
                )
        elif mt == "divergence_free_flow":
            ndim = int(kw.get("ndim", 2))
            if ndim not in (2, 3):
                err("ndim must be 2 or 3", "Set model_kwargs.ndim to 2 or 3.")
        elif mt == "blurring_diffusion":
            if int(kw.get("num_timesteps", 1000)) < 1:
                err("num_timesteps must be >= 1", "Set model_kwargs.num_timesteps >= 1.")
            if float(kw.get("sigma_min", 0.01)) > float(kw.get("sigma_max", 0.1)):
                err("sigma_min must be <= sigma_max", "Swap/adjust the sigma bounds.")
        elif mt == "hierarchical_vae_ladder":
            ld = kw.get("latent_dims")
            nl = kw.get("num_layers")
            if isinstance(ld, (list, tuple)) and nl is not None and len(ld) != int(nl):
                err(
                    f"len(latent_dims)={len(ld)} != num_layers={nl}",
                    "Make latent_dims have exactly num_layers entries.",
                )
        elif mt == "hyperspherical_vae":
            d = kw.get("latent_dim")
            if d is not None and not (2 <= int(d) <= 64):
                warn(
                    f"latent_dim={d} outside [2, 64]; vMF Bessel-ratio numerics "
                    "degrade outside this range",
                    "Prefer latent_dim in [2, 64].",
                )
        elif mt == "moe_vae":
            ne = kw.get("num_experts")
            if ne is not None and int(ne) < 2:
                err("num_experts must be >= 2", "Set model_kwargs.num_experts >= 2.")
        elif mt == "progressive_gan":
            mr = int(kw.get("max_resolution", 256))
            if mr < 4 or (mr & (mr - 1)) != 0:
                err(
                    f"max_resolution ({mr}) must be a power of two >= 4",
                    "Set model_kwargs.max_resolution to 4, 8, 16, ... 256, 512.",
                )
        elif mt == "octave_conv":
            a = float(kw.get("alpha", 0.5))
            if not (0.0 <= a <= 1.0):
                err("alpha must be in [0, 1]", "Set model_kwargs.alpha in [0, 1].")
            elif a in (0.0, 1.0):
                warn(
                    f"alpha={a} degenerates octave conv to a plain/half-res conv",
                    "Use 0 < alpha < 1 to exercise the octave decomposition.",
                )
        elif mt == "gated_gnn":
            steps = int(kw.get("num_steps", 5))
            if steps < 1:
                err("num_steps must be >= 1", "Set model_kwargs.num_steps >= 1.")
            elif steps > 10:
                warn(
                    f"num_steps={steps} > 10 may exhaust memory on dense k-space graphs",
                    "Consider num_steps <= 10.",
                )
            if int(kw.get("num_edge_types", 4)) < 1:
                err(
                    "num_edge_types must be >= 1",
                    "Set model_kwargs.num_edge_types >= 1.",
                )

        if not results:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="phase3_model_constraints",
                    message=f"model_type='{mt}' has no Phase-3 constraint violations",
                    severity="info",
                )
            )
        return results

    def check_model_contract_declared(self, config: TrainingSettings) -> HealthCheckResult:
        """Report (no-gate) whether the model declares its dimension contract.

        Layer-1(a) of the dimension-contract plan. Surfaces, per arm, whether the
        resolved model declares ``spatial_dims`` + a domain in its
        ``ModelCapabilities``. Report-only (``info``) until the high-traffic
        back-fill lands and the corpus is validated — the default-deny promotion
        (undeclared + 3D/complex/multi-coil → error) lives in
        ``check_data_model_compatibility``. See ``docs/dimension_contract.rst``.
        """
        model = getattr(config, "model", None)
        model_type = getattr(model, "model_type", None) if model else None
        if not model_type:
            return HealthCheckResult(
                passed=True,
                check_name="model_contract_declared",
                message="No model.model_type to inspect.",
                severity="info",
            )
        from spectramr.models.registry import MODEL_REGISTRY, get_model_capabilities

        if model_type not in MODEL_REGISTRY:
            # check_registered_model_resolves owns the unregistered case.
            return HealthCheckResult(
                passed=True,
                check_name="model_contract_declared",
                message=f"Model {model_type!r} not in registry; skipped.",
                severity="info",
            )
        from spectramr.models.capabilities import CONTRACT_FIELDS

        caps = get_model_capabilities(model_type)
        if caps is None:
            missing = list(CONTRACT_FIELDS)
        else:
            missing = [f for f in CONTRACT_FIELDS if getattr(caps, f, None) is None]
        if not missing:
            return HealthCheckResult(
                passed=True,
                check_name="model_contract_declared",
                message=f"Model {model_type!r} declares its dimension contract.",
                severity="info",
            )
        return HealthCheckResult(
            passed=True,  # report-only (info); promotion to error is corpus-gated
            check_name="model_contract_declared",
            message=(
                f"Model {model_type!r} leaves dimension-contract fields "
                f"undeclared: {', '.join(missing)}. The audit fail-soft skips "
                "dimension checks for this model until they are declared."
            ),
            severity="info",
            category="dimension_contract",
            yaml_keys=["model.model_type"],
            fix_hint=(
                "Declare spatial_dims + input_domain/output_domain on the "
                "@register_model decorator (see docs/dimension_contract.rst)."
            ),
        )
