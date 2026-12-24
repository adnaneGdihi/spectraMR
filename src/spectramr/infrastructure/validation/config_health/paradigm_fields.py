"""Paradigm required fields, themed strategy."""

from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class ParadigmFieldHealthChecks:
    """Paradigm required fields, themed strategy."""

    # Per-paradigm required fields. Each entry: (training_mode_substring,
    # required_dotted_paths, suggestion).
    # Paradigm-required fields. Only list fields that have NO sensible
    # schema default — anything with `default=...` in Pydantic is by
    # design and should not fire here. Both the previously-listed
    # `vae.kl_beta_end` (default=1.0) and `diffusion.num_timesteps`
    # (which doesn't even exist — the real field is `diffusion.timesteps`,
    # default=1000) were removed because they fired on every paradigm arm.
    # Per-paradigm required fields list. New entries here MUST point at a
    # field that actually lives in `src/config/schemas/` AND has no sensible
    # default — i.e. the field's absence really does break training.
    #
    # Each entry: (substring matched against strategy_class+training_mode,
    # required dotted paths, fix_hint).
    _PARADIGM_REQUIREMENTS: list[tuple[str, list[tuple[str, ...]], str]] = [  # noqa: RUF012
        # DiffusionTrainingStrategy reads `config.training.diffusion.timesteps`
        # at __init__. When the YAML omits the `training.diffusion` block,
        # the field defaults to None and the strategy dies with a misleading
        # `Missing required config: training.diffusion.num_timesteps` error
        # (the path it prints isn't even right — see diffusion.py:103).
        # Surfaced by stage2_ldm_ulf_to_hf in cluster smoke 2026-05-05.
        (
            "diffusion",
            [("training", "diffusion")],
            "Add a 'training.diffusion:' block (timesteps, noise_schedule, "
            "prediction_type). See src/config/schemas/training/base.py "
            "DiffusionTrainingConfigSchema for the full field set.",
        ),
        # VAEStrategy reads `config.training.vae.kl_beta_end` during the
        # KL-warmup schedule. When the `training.vae` block is omitted the
        # strategy silently uses a hard-coded fallback (kl_beta_end=1.0)
        # which produces posterior collapse on configs that expected a
        # higher KL weight. CLAUDE.md pitfall #9 — surface the missing
        # block at audit time instead of letting it fall back silently.
        (
            "vae",
            [("training", "vae")],
            "Add a 'training.vae:' block with kl_beta_end (and other VAE "
            "hyperparameters). See LatentTrainingConfigSchema in "
            "src/spectramr/config/schemas/training/base.py for the full field set.",
        ),
    ]

    def check_paradigm_required_fields(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Reject configs missing paradigm-required fields that today fall back silently."""
        results: list[HealthCheckResult] = []
        training = getattr(config, "training", None)
        if training is None:
            return results
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_key

        strategy_class = getattr(training, "strategy_class", "") or ""
        # Family (paradigm) and variant (declared key) both select requirements.
        marker = (
            f"{strategy_class} {self._paradigm(config)} {declared_strategy_key(config)}".lower()
        )

        for substring, required_paths, hint in self._PARADIGM_REQUIREMENTS:
            if substring not in marker:
                continue
            # The bare 'diffusion' rule must not fire on the SELF-CONTAINED diffusion
            # families, which own their own ``training.<name>`` block and never read
            # ``training.diffusion``. Match EXACT strategy names (not the short
            # substrings 'cold_diffusion'/'guided_diffusion') so a future
            # ``*_guided_diffusion`` that DOES read training.diffusion is not wrongly
            # exempted, and the canonical k-space/graph diffusion arms (which set
            # training.diffusion) still go through the requirement below.
            self_contained_diffusion = (
                "field_cold_diffusion",
                "field_guided_diffusion",
                "levy_diffusion",
                "qspace_diffusion",
            )
            if (
                substring == "diffusion"
                and any(s in marker for s in self_contained_diffusion)
                and self._attr_path_get(config, ("training", "diffusion")) is None
            ):
                continue
            for path in required_paths:
                value = self._attr_path_get(config, path)
                if value is None:
                    results.append(
                        HealthCheckResult(
                            passed=False,
                            check_name="paradigm_required_fields",
                            message=(
                                f"Strategy looks like {substring!r} but "
                                f"required field '{'.'.join(path)}' is unset. "
                                "The loader will fall back to a default that "
                                "may silently break training."
                            ),
                            severity="error",
                            category="paradigm_required_fields",
                            yaml_keys=[".".join(path)],
                            fix_hint=hint,
                        )
                    )
        if not results:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="paradigm_required_fields",
                    message="All paradigm-required fields are present.",
                    severity="info",
                    category="paradigm_required_fields",
                )
            )
        return results

    def check_pinn_has_enabled_term(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """A PINN arm must enable at least one term, by a list entry or an ``enable_*`` flag."""
        from spectramr.infrastructure.training.strategies.pinn_terms import require_enabled_term
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_key

        training = getattr(config, "training", None)
        if training is None:
            return []
        strategy_class = getattr(training, "strategy_class", "") or ""
        if "pinn" not in f"{strategy_class} {declared_strategy_key(config)}".lower():
            return []
        try:
            require_enabled_term(config.losses)
        except ValueError as exc:
            return [
                HealthCheckResult(
                    passed=False,
                    check_name="pinn_has_enabled_term",
                    message=str(exc),
                    severity="error",
                    category="paradigm_required_fields",
                    yaml_keys=["losses.pinn", "losses.image_losses"],
                )
            ]
        return []

    def check_themed_strategy_requires_themed_component(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Themed generic-base aliases must wire a registered themed component.

        PR-0 (2026-05-28 façade triage,
        ``TODO/pr0_facade_strategy_triage_2026_05_28.md``): keys such as
        ``tropical_mrf`` / ``koopman_fmri`` / ``sheaf_kspace`` route to a
        generic base strategy that does NOT branch on the key. Unless the
        YAML wires a *registered* loss or model that encodes the advertised
        mathematics, the run silently degrades to a vanilla baseline —
        CLAUDE.md pitfall #9. The SSOT requirement map lives in
        ``themed_strategy_components.THEMED_GENERIC_COMPONENTS``.
        """
        from spectramr.infrastructure.validation.themed_strategy_components import (
            themed_component_status,
        )

        check_name = "themed_strategy_requires_themed_component"
        training = getattr(config, "training", None)  # noqa: F841
        # A themed key aliases a generic base class: the variant is the key, not the paradigm.
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_key

        key = declared_strategy_key(config)

        declared: set[str] = set()
        losses_cfg = getattr(config, "losses", None)
        if losses_cfg is not None:
            for attr in LOSS_LIST_DOMAINS:
                for entry in getattr(losses_cfg, attr, None) or []:
                    if getattr(entry, "enabled", True) is False:
                        continue
                    name = (
                        getattr(entry, "name", None)
                        or getattr(entry, "loss_type", None)
                        or getattr(entry, "type", None)
                    )
                    if name:
                        declared.add(str(name))
        model_type = getattr(getattr(config, "model", None), "model_type", None)

        status = themed_component_status(key, declared, model_type)
        if not status.applicable:
            return HealthCheckResult(
                True,
                check_name,
                f"training_mode={key!r} is not a themed generic-base alias.",
                "info",
            )
        if status.satisfied:
            return HealthCheckResult(
                True,
                check_name,
                f"training_mode={key!r} wires themed component(s): {list(status.matched)}.",
                "info",
            )
        want_l = sorted(status.required.get("losses", set()))
        want_m = sorted(status.required.get("models", set()))
        return HealthCheckResult(
            False,
            check_name,
            (
                f"training_mode={key!r} routes to a generic base strategy but "
                "the config wires none of its paradigm-specific components, so "
                "it silently runs as a vanilla baseline (pitfall #9). "
                f"model_type={model_type!r}, declared_losses={sorted(declared)}."
            ),
            "error",
            category="themed_strategy_requires_themed_component",
            yaml_keys=["training.strategy_class", "losses", "model.model_type"],
            fix_hint=(
                f"Wire at least one required loss {want_l} or set model_type to "
                f"one of {want_m}. Otherwise reclassify the key as an honest "
                "reconstruction/diffusion baseline (drop the novelty claim)."
            ),
        )
