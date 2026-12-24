"""Multi-contrast model support."""

from typing import Any

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import model_registry


def _contrast_aware_critics(registry: dict[str, Any]) -> tuple[list[str], int]:
    """Registered discriminator names, and which of them declare contrast support.

    Returns ``(aware_names, total_names)``. There is no longer a ``None`` arm:
    it existed to report an unimportable ``IDiscriminator`` as an *unknown*
    denominator rather than a constant (non-negotiable 18), and reading the
    declared role imports nothing, so the absence it guarded cannot occur.

    This exists because the sentence it feeds used to be hard-coded as
    "0 of 21". No registry has ever held 21: when that constant was written
    ``MODEL_REGISTRY`` carried 14 discriminator *names* (``patch_gan`` and
    ``patchgan_discriminator`` being two names for one class) and
    ``ModelFactory``'s separate registry carried 13. So it was already wrong,
    and it could not self-correct: the day a critic declares the flag, the
    check stops firing on that arm, and the now-false sentence stays on every
    *other* arm with nobody reading it.

    That day has since arrived -- ``sense_bridge_patchgan_conditioned`` declares
    the flag (#1931 half 2), moving the census off zero -- which is the whole
    argument for recomputing rather than quoting. No number is repeated in this
    docstring for the same reason; run the function.

    A name counts as a critic if it was **registered** as one -- ``role=
    "discriminator"`` on ``register_model``. That replaces an
    ``IDiscriminator``-subclass-or-module-path union (#1916/#1932): the union
    was a second resolver for "is this a critic", guessing from two unrelated
    properties what registration can simply state, and this function then
    disagreed with ``ModelRegistry``'s own bucketing about the denominator it
    publishes. Measured at the swap: the union answered **15**, the declared
    role answers **21**, and the union is a strict subset (0 names the role
    misses), so this also satisfies the criterion the union was chosen for --
    "none of them" asserted over the *widest* candidate set, not the narrowest.
    The 6 it adds are critics no heuristic could see: they neither subclass
    ``IDiscriminator`` nor ship from a ``discriminators`` module
    (``ldm_*_latent_discriminator``, ``wasserstein_discriminator``,
    ``domain_discriminator``, ``kan_discriminator``).

    The count is over names, not classes, because names are what a YAML writes.
    """
    critics = [name for name, entry in registry.items() if entry.get("role") == "discriminator"]
    # Read the NESTED capability, not a top-level key (#1916). ``register_model``
    # no longer fans conditioning flags out to the entry dict -- there is one
    # owner now -- so a ``registry[n].get(...)`` here would answer False for
    # every critic and print "0 aware" forever, which is the precise silent
    # zero this function was written to stop quoting. ``getattr`` on the
    # capabilities object keeps a hand-built fake entry (no ``capabilities``
    # key) answering False rather than raising.
    aware = sorted(
        n
        for n in critics
        if getattr(registry[n].get("capabilities"), "supports_contrast_conditioning", None)
    )
    return aware, len(critics)


class MultiContrastHealthChecks:
    """Multi-contrast model support."""

    def check_multi_contrast_model_support(self, config: TrainingSettings) -> HealthCheckResult:
        """``data.multi_contrast.enabled`` requires contrast-aware *consumers*.

        Pattern C (per-sample FiLM conditioning) is opt-in via
        ``data.multi_contrast.enabled: true``. Every model the batch reaches
        must declare ``supports_contrast_conditioning=True`` on its
        ``@register_model`` decorator -- otherwise ``contrast_idx`` is emitted
        on every batch and silently dropped, exactly the silent fallback this
        audit ladder exists to prevent.

        **Two consumers, not one.** Until 2026-09-07 this check read only
        ``model.model_type``, so an arm passed while doing precisely what the
        check forbids: ``experiment_11_sense_bridge_critic`` pairs a
        contrast-aware generator (``kspace_cold_diffusion``, flag ``True``)
        with a critic (``sense_bridge_patchgan``, flag ``False``) and audited
        clean (#1931). The critic is resolved from
        ``model.discriminator_component.name`` -- the same accessor
        ``ModelBuilder.build_discriminator`` uses, and the only spelling the
        corpus uses (23 arms; the legacy ``model.discriminator`` and
        ``training.gan.discriminator`` layouts are used by 0 arms each and are
        not declared schema fields, so ``extra="ignore"`` drops them anyway).

        **Why the critic's unregistered branch FAILS where the generator's
        defers.** An unknown ``model.model_type`` is deferred to
        ``check_model_registry`` -- but that check reads
        ``config.model.model_type`` only, and no check in this ladder
        validates ``discriminator_component.name``. Deferring would defer to
        nobody, and passing would infer support from absence (non-negotiable
        18: absent is a state to report, never a state to infer). Measured
        2026-09-07: ``MODEL_REGISTRY`` (which owns the capability flags) and
        ``ModelFactory``'s ``ModelRegistry`` (which owns buildability) have
        divergent membership in both directions, so absence here is genuinely
        "unknown", not "unsupported" (#1932). 4 corpus arms name a critic absent
        from ``MODEL_REGISTRY`` yet buildable (``patch_gan_discriminator`` x3,
        ``patchgan`` x1); all 4 have ``multi_contrast`` off, so this branch
        costs 0 arms today.

        Both consumers are reported in **one** result. A chain of early
        returns would surface the generator only, and the user would fix it,
        re-run, and meet the critic on the second pass.
        """
        data = getattr(config, "data", None)
        mc = getattr(data, "multi_contrast", None) if data is not None else None
        if mc is None or not getattr(mc, "enabled", False):
            return HealthCheckResult(
                passed=True,
                check_name="multi_contrast_model_support",
                message="data.multi_contrast disabled; skipping.",
                severity="info",
            )

        model = getattr(config, "model", None)
        model_type = getattr(model, "model_type", None) if model is not None else None
        if not model_type:
            return HealthCheckResult(
                passed=False,
                check_name="multi_contrast_model_support",
                message="data.multi_contrast.enabled=True but model.model_type is missing.",
                severity="error",
                category="silent_fallback",
                yaml_keys=["model.model_type", "data.multi_contrast.enabled"],
                fix_hint=(
                    "Set model.model_type to a contrast-conditioning model "
                    "(e.g. 'geo_mamba_unet' or 'latent_gan_generator')."
                ),
            )

        # Lazy import to avoid circular/registry-bootstrap issues.
        try:
            from spectramr.models.registry_capability_queries import (
                list_models_with_capability,
                model_supports,
            )

            MODEL_REGISTRY = model_registry(populate="always")  # noqa: N806
        except Exception as exc:
            return HealthCheckResult(
                passed=True,
                check_name="multi_contrast_model_support",
                message=f"Model registry unavailable; skipping support check ({exc}).",
                # A ``passed=True`` result is filtered out of ``report.warnings``
                # (which requires ``not passed``), so labelling this "warning" made
                # it an invisible non-warning. It is a genuine SKIP — label it
                # "info" so it is not a phantom warning that never surfaces.
                severity="info",
            )

        problems: list[str] = []
        yaml_keys: list[str] = ["data.multi_contrast.enabled"]
        hints: list[str] = []
        notes: list[str] = []

        # ---- consumer 1: the generator (``model.model_type``) ----
        if model_type not in MODEL_REGISTRY:
            # check_model_registry handles this case explicitly elsewhere.
            notes.append(
                f"model_type={model_type!r} not in registry; deferred to check_model_registry"
            )
        elif model_supports(model_type, "supports_contrast_conditioning"):
            notes.append(f"model_type={model_type!r} supports contrast conditioning")
        else:
            compatible = list_models_with_capability("supports_contrast_conditioning")
            problems.append(
                f"model_type={model_type!r} does not declare supports_contrast_conditioning=True"
            )
            yaml_keys.append("model.model_type")
            hints.append(
                f"For the generator: either set data.multi_contrast.enabled=False, "
                f"or pick one of: "
                f"{compatible if compatible else '<no models declare this capability>'}. "
                f"To add support to a new model, set "
                f"@register_model(..., supports_contrast_conditioning=True) "
                f"and accept a `contrast_idx` kwarg in its forward()."
            )

        # ---- consumer 2: the critic (``model.discriminator_component.name``) ----
        # ``ModelComponentSchema.name`` defaults to ``""``, not ``None``, so an
        # undeclared critic must be tested as falsy rather than ``is None``.
        disc_component = getattr(model, "discriminator_component", None)
        disc_name = getattr(disc_component, "name", None) if disc_component is not None else None
        if not disc_name:
            notes.append("no discriminator declared")
        elif disc_name not in MODEL_REGISTRY:
            # NOT deferred, and NOT passed -- see the docstring. Nothing else
            # validates this key, so silence here would be manufactured.
            problems.append(
                f"discriminator_component.name={disc_name!r} is absent from "
                f"MODEL_REGISTRY, so its contrast-conditioning capability "
                f"cannot be established"
            )
            yaml_keys.append("model.discriminator_component.name")
            hints.append(
                f"For the critic: {disc_name!r} is not in MODEL_REGISTRY (it may still "
                f"build -- ModelFactory keeps a separate registry -- but no capability "
                f"flags are recorded for it, and no audit check validates this key -- #1932). "
                f"Register it with @register_model(..., supports_contrast_conditioning=...) "
                f"so the declaration is auditable, or set "
                f"data.multi_contrast.enabled=False."
            )
        elif model_supports(disc_name, "supports_contrast_conditioning"):
            notes.append(f"discriminator={disc_name!r} supports contrast conditioning")
        else:
            problems.append(
                f"discriminator_component.name={disc_name!r} does not declare "
                f"supports_contrast_conditioning=True"
            )
            yaml_keys.append("model.discriminator_component.name")
            census = _contrast_aware_critics(MODEL_REGISTRY)
            if census[0]:
                available = f"contrast-aware discriminators available: {census[0]}"
            else:
                available = (
                    f"no registered discriminator declares "
                    f"supports_contrast_conditioning=True (0 of {census[1]} "
                    f"discriminator names), so there is no drop-in replacement"
                )
            hints.append(
                f"For the critic: {available} -- see #1931. Either set "
                "data.multi_contrast.enabled=False, drop "
                "model.discriminator_component, or teach the critic to consume "
                "contrast_idx (accept the kwarg in discriminate()/forward(), then set "
                "@register_model(..., supports_contrast_conditioning=True))."
            )

        if not problems:
            return HealthCheckResult(
                passed=True,
                check_name="multi_contrast_model_support",
                message="; ".join(notes) + ".",
                severity="info",
            )

        # A strategy that renders physics per contrast is the consumer; the models never see it.
        from spectramr.infrastructure.validation.inference import contrast_id_consumer

        consumer = contrast_id_consumer(config)
        if consumer:
            return HealthCheckResult(
                passed=True,
                check_name="multi_contrast_model_support",
                message=(
                    f"contrast_idx is consumed by {consumer} (per-contrast "
                    "physics), not by the models, which stay contrast-agnostic: "
                    + "; ".join(problems)
                    + "."
                ),
                severity="info",
            )

        return HealthCheckResult(
            passed=False,
            check_name="multi_contrast_model_support",
            message=(
                "data.multi_contrast.enabled=True but "
                + "; ".join(problems)
                + ". contrast_idx will be silently dropped at the model boundary."
            ),
            severity="error",
            category="silent_fallback",
            yaml_keys=yaml_keys,
            fix_hint=" ".join(hints),
        )
