"""Vendor support, latent decode resolution."""

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.patch_plan import declared_patch_size
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import model_registry


class VendorHealthChecks:
    """Vendor support, latent decode resolution."""

    def check_vendor_model_support(self, config: TrainingSettings) -> HealthCheckResult:
        """``data.multi_contrast.vendor_map`` requires a vendor-aware model.

        The vendor / protocol soft-prompt path (multi-contrast Item 4) is
        opt-in via a non-empty ``data.multi_contrast.vendor_map`` (paired
        with ``n_vendors``). When set, the data pipeline emits a
        ``vendor_id`` long tensor on every batch and the strategy is
        expected to feed it through ``VendorPromptEmbedding`` (or a model
        that accepts the kwarg directly). The chosen ``model.model_type``
        must declare ``supports_vendor_conditioning=True`` on its
        ``@register_model`` decorator -- otherwise ``vendor_id`` is
        silently dropped, the same anti-pattern this audit ladder exists
        to prevent. Mirrors ``check_multi_contrast_model_support`` for
        symmetry.
        """
        data = getattr(config, "data", None)
        mc = getattr(data, "multi_contrast", None) if data is not None else None
        vendor_map = getattr(mc, "vendor_map", None) if mc is not None else None
        n_vendors = int(getattr(mc, "n_vendors", 0)) if mc is not None else 0
        if not vendor_map and n_vendors == 0:
            return HealthCheckResult(
                passed=True,
                check_name="vendor_model_support",
                message="data.multi_contrast.vendor_map empty; skipping.",
                severity="info",
            )

        # Consistency check: when both are set, they must agree.
        if vendor_map and n_vendors and len(vendor_map) != n_vendors:
            return HealthCheckResult(
                passed=False,
                check_name="vendor_model_support",
                message=(
                    f"data.multi_contrast.vendor_map has {len(vendor_map)} entries "
                    f"but n_vendors={n_vendors}. The two must agree."
                ),
                severity="error",
                category="schema",
                yaml_keys=[
                    "data.multi_contrast.vendor_map",
                    "data.multi_contrast.n_vendors",
                ],
                fix_hint=(
                    f"Set n_vendors={len(vendor_map)} to match vendor_map, or "
                    "remove vendor_map to disable vendor conditioning."
                ),
            )

        model = getattr(config, "model", None)
        # The model's prompt table must be as wide as the data's vendor ids.
        model_nv = ((getattr(model, "model_kwargs", None) or {}) if model else {}).get("n_vendors")
        if model_nv is not None and int(model_nv) != len(vendor_map or {}):
            return HealthCheckResult(
                passed=False,
                check_name="vendor_model_support",
                message=(
                    f"model.model_kwargs.n_vendors={model_nv} but data.multi_contrast.vendor_map "
                    f"names {len(vendor_map or {})} vendors; the prompt table and the ids disagree."
                ),
                severity="error",
                category="schema",
                yaml_keys=["model.model_kwargs.n_vendors", "data.multi_contrast.vendor_map"],
            )
        model_type = getattr(model, "model_type", None) if model is not None else None
        if not model_type:
            return HealthCheckResult(
                passed=False,
                check_name="vendor_model_support",
                message=("data.multi_contrast.vendor_map is set but model.model_type is missing."),
                severity="error",
                category="silent_fallback",
                yaml_keys=["model.model_type", "data.multi_contrast.vendor_map"],
            )

        try:
            from spectramr.models.registry_capability_queries import (
                list_models_with_capability,
                model_supports,
            )

            MODEL_REGISTRY = model_registry(populate="always")  # noqa: N806
        except Exception as exc:
            return HealthCheckResult(
                passed=True,
                check_name="vendor_model_support",
                message=f"Model registry unavailable; skipping support check ({exc}).",
                # A ``passed=True`` result is filtered out of ``report.warnings``
                # (which requires ``not passed``), so labelling this "warning" made
                # it an invisible non-warning. It is a genuine SKIP — label it
                # "info" so it is not a phantom warning that never surfaces.
                severity="info",
            )

        if model_type not in MODEL_REGISTRY:
            return HealthCheckResult(
                passed=True,
                check_name="vendor_model_support",
                message=(
                    f"model_type={model_type!r} not in registry; deferred to check_model_registry."
                ),
                severity="info",
            )

        if model_supports(model_type, "supports_vendor_conditioning"):
            return HealthCheckResult(
                passed=True,
                check_name="vendor_model_support",
                message=f"model_type={model_type!r} supports vendor conditioning.",
                severity="info",
            )

        compatible = list_models_with_capability("supports_vendor_conditioning")
        return HealthCheckResult(
            passed=False,
            check_name="vendor_model_support",
            message=(
                f"data.multi_contrast.vendor_map is set but model_type="
                f"{model_type!r} does not declare supports_vendor_conditioning=True. "
                "vendor_id will be silently dropped at the model boundary."
            ),
            severity="error",
            category="silent_fallback",
            yaml_keys=[
                "data.multi_contrast.vendor_map",
                "model.model_type",
            ],
            fix_hint=(
                (
                    f"Either remove data.multi_contrast.vendor_map (and "
                    f"n_vendors), or pick one of: {compatible}."
                )
                if compatible
                else (
                    "Vendor conditioning is NOT IMPLEMENTED anywhere in the "
                    "framework yet -- this is a framework gap, not a wrong "
                    "model choice, so no model_type will satisfy this check. "
                    "Zero of the registered models declare "
                    "supports_vendor_conditioning, no model's forward() or "
                    "__init__ takes a vendor argument, and "
                    "VendorPromptEmbedding "
                    "(models/blocks/vendor_prompt_embedding.py) has zero "
                    "instantiations. Remove data.multi_contrast.vendor_map "
                    "(and n_vendors) to proceed. To BUILD the capability: "
                    "wire VendorPromptEmbedding into a generator, accept a "
                    "`vendor_id` kwarg in its forward(), and register it with "
                    "@register_model(..., supports_vendor_conditioning=True)."
                )
            ),
        )

    def check_latent_decode_resolution(self, config: TrainingSettings) -> HealthCheckResult:
        """Latent models must define a decoder when target spatial resolution exceeds latent."""
        model = getattr(config, "model", None)
        data = getattr(config, "data", None)
        if model is None or data is None:
            return HealthCheckResult(
                passed=True,
                check_name="latent_decode_resolution",
                message="No model or data section.",
                severity="info",
            )
        model_type = (getattr(model, "model_type", "") or "").lower()
        if "latent" not in model_type:
            return HealthCheckResult(
                passed=True,
                check_name="latent_decode_resolution",
                message="Not a latent model; skipping.",
                severity="info",
            )
        kwargs = getattr(model, "model_kwargs", None) or {}
        if not isinstance(kwargs, dict):
            return HealthCheckResult(
                passed=True,
                check_name="latent_decode_resolution",
                message="model_kwargs is not a dict.",
                severity="info",
            )
        latent_h = kwargs.get("latent_height")
        latent_w = kwargs.get("latent_width")
        patch_size = declared_patch_size(data.sampling, "the latent-grid check")
        if patch_size is None or latent_h is None or latent_w is None:
            return HealthCheckResult(
                passed=True,
                check_name="latent_decode_resolution",
                message="Latent or patch dimensions not declared; skipping.",
                severity="info",
            )
        target_h, target_w = int(patch_size[0]), int(patch_size[1])
        if target_h <= int(latent_h) and target_w <= int(latent_w):
            return HealthCheckResult(
                passed=True,
                check_name="latent_decode_resolution",
                message="Latent dims >= target dims; no decode required.",
                severity="info",
            )
        # Validation strategy already calls model.sample() for latent diffusion
        # (Phase B3 fix), so this is a soft warning rather than an error.
        if "diffusion" in model_type:
            return HealthCheckResult(
                passed=True,
                check_name="latent_decode_resolution",
                message=(
                    "Latent diffusion: validation uses model.sample() which decodes "
                    "back to image space (Phase B3 code fix)."
                ),
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="latent_decode_resolution",
            message=(
                f"Latent model with latent dims ({latent_h}x{latent_w}) but target "
                f"patch_size ({target_h}x{target_w}) is larger; decoder must be wired up."
            ),
            severity="warning",
            category="shape_mismatch",
            yaml_keys=[
                "model.model_kwargs.latent_height",
                "model.model_kwargs.latent_width",
                "data.sampling.patch_size",
            ],
            fix_hint=(
                "Either expose decoder dims via model_kwargs.decode_to_image_space=True "
                "or shrink data.sampling.patch_size to the latent grid."
            ),
        )
