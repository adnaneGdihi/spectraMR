"""Model/target output domain."""

from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class OutputDomainHealthChecks:
    """Model/target output domain."""

    def check_model_loss_output_domain(self, config: TrainingSettings) -> HealthCheckResult:
        """Reject ``model.output_domain`` ≠ ``losses.output_domain`` mismatches.

        The kspace_cold_diffusion family flooded the cluster smoke tests
        with this exact pattern: a model declared as outputting one
        domain, paired with a losses block declaring a different
        ``output_domain``. The implicit FFT/iFFT auto-bridge in
        :class:`LossBuilder` covers some directions silently, but
        ``model.output_domain == 'kspace'`` against
        ``losses.output_domain == 'image'`` is a real bug that
        produces meaningless gradients.

        Skipped when the model is unannotated (legacy escape hatch) or
        when ``losses.output_domain`` is unset.
        """
        from spectramr.models.capabilities import ModelCapabilities
        from spectramr.models.registry import MODEL_REGISTRY

        model_cfg = getattr(config, "model", None)
        losses_cfg = getattr(config, "losses", None)
        if model_cfg is None or losses_cfg is None:
            return HealthCheckResult(
                passed=True,
                check_name="model_loss_output_domain",
                message="model or losses section absent; skipping.",
                severity="info",
            )
        loss_out = (losses_cfg.policy.output_domain if losses_cfg else None) or None
        if not loss_out:
            return HealthCheckResult(
                passed=True,
                check_name="model_loss_output_domain",
                message="losses.output_domain unset; skipping.",
                severity="info",
            )
        model_type = getattr(model_cfg, "model_type", None)
        entry = MODEL_REGISTRY.get(model_type) if model_type else None
        caps = entry.get("capabilities") if entry else None
        if not isinstance(caps, ModelCapabilities) or caps.output_domain is None:
            return HealthCheckResult(
                passed=True,
                check_name="model_loss_output_domain",
                message=(f"model_type={model_type!r} unannotated; cross-check skipped."),
                severity="info",
            )

        model_out = caps.output_domain
        # Models can declare a tuple of output domains (e.g.
        # cs_mno_operator handles both pde_grid and image). If any
        # element matches the loss-side declaration, we're good.
        model_out_set = set(model_out) if isinstance(model_out, (tuple, list)) else {model_out}
        if loss_out in model_out_set:
            return HealthCheckResult(
                passed=True,
                check_name="model_loss_output_domain",
                message=(
                    f"model.output_domain={model_out!r} matches losses.output_domain={loss_out!r}."
                ),
                severity="info",
            )

        # Auto-bridged patterns:
        # - image-output model + kspace_losses (LossBuilder auto-FFT)
        # - image-output model + complex_losses (LossBuilder auto-cast)
        # - pde_grid ↔ image are tensor-shape equivalent: both are
        #   real-valued [B, C, *spatial] tensors. L1/L2/SSIM work
        #   identically on either. Treating them as compatible avoids
        #   forcing PDE benchmark YAMLs to invent a `losses.output_domain:
        #   pde_grid` value the LossConfigSchema doesn't currently accept.
        bridged = any(
            (mo == "image" and loss_out == "kspace")
            or (mo == "image" and loss_out == "complex_image")
            or (mo == "pde_grid" and loss_out == "image")
            or (mo == "image" and loss_out == "pde_grid")
            for mo in model_out_set
        )
        if bridged:
            return HealthCheckResult(
                passed=True,
                check_name="model_loss_output_domain",
                message=(
                    f"model.output_domain={model_out!r}, "
                    f"losses.output_domain={loss_out!r}: bridged "
                    "automatically by LossBuilder (legacy implicit "
                    "auto-bridge — Phase 4d migration pending)."
                ),
                severity="info",
            )

        lists = [getattr(losses_cfg, name, None) or [] for name in LOSS_LIST_DOMAINS]
        if any(lists) and not any(self._bridged_entries(config, entries) for entries in lists):
            return HealthCheckResult(
                passed=True,
                check_name="model_loss_output_domain",
                message="every declared loss is computed by the strategy on its own tensors.",
                severity="info",
            )

        return HealthCheckResult(
            passed=False,
            check_name="model_loss_output_domain",
            message=(
                f"model_type={model_type!r} declares output_domain="
                f"{model_out!r} but losses.output_domain={loss_out!r}. "
                "No auto-bridge for this direction; fix the YAML "
                "(adapters.pre_loss_pred is retired, #1777)."
            ),
            severity="error",
            category="model_loss_output_domain",
            yaml_keys=["model.model_type", "losses.output_domain"],
            fix_hint=(f"Change losses.output_domain to {model_out!r} (match the model)."),
        )

    def check_target_domain_matches_registered_output_domain(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """Reject ``model.target_domain`` ≠ the model's registered output_domain.

        ``model.target_domain`` is Priority-1 in
        :func:`spectramr.infrastructure.training.utils.domain_inference.infer_output_domain`
        — it OVERRIDES the registered ``output_domain`` capability and drives
        :func:`needs_ifft_for_visualization`. A YAML that sets
        ``target_domain: kspace`` on a model registered ``output_domain="image"``
        makes the validation writer IFFT an already-image prediction → k-space
        rendered as an image (DC-blob + concentric rings): the E-VIZ2 smoke
        finding (2026-06-16, exp_p7). The sibling
        :meth:`check_model_loss_output_domain` reads the *registered* domain, not
        ``target_domain``, so it never caught this override (the audit gap).

        Skipped when ``target_domain`` is unset, or when the model is unannotated
        (legacy escape hatch — unannotated models rely on the
        ``KNOWN_*_OUTPUT_MODELS`` sets and cannot be cross-checked here; the
        holistic VF-family domain re-classification is the tracked follow-up).
        """
        from spectramr.models.capabilities import ModelCapabilities
        from spectramr.models.registry import MODEL_REGISTRY

        model_cfg = getattr(config, "model", None)
        if model_cfg is None:
            return HealthCheckResult(
                passed=True,
                check_name="target_domain_output_domain",
                message="model section absent; skipping.",
                severity="info",
            )
        target_domain = getattr(model_cfg, "target_domain", None) or None
        if not target_domain:
            return HealthCheckResult(
                passed=True,
                check_name="target_domain_output_domain",
                message="model.target_domain unset; skipping.",
                severity="info",
            )
        target_domain = str(target_domain).lower()
        model_type = getattr(model_cfg, "model_type", None)
        entry = MODEL_REGISTRY.get(model_type) if model_type else None
        caps = entry.get("capabilities") if entry else None
        if not isinstance(caps, ModelCapabilities) or caps.output_domain is None:
            return HealthCheckResult(
                passed=True,
                check_name="target_domain_output_domain",
                message=(
                    f"model_type={model_type!r} unannotated; target_domain cross-check skipped."
                ),
                severity="info",
            )
        model_out = caps.output_domain
        model_out_set = {
            str(d).lower()
            for d in (model_out if isinstance(model_out, (tuple, list)) else (model_out,))
        }
        if target_domain in model_out_set:
            return HealthCheckResult(
                passed=True,
                check_name="target_domain_output_domain",
                message=(
                    f"model.target_domain={target_domain!r} matches registered "
                    f"output_domain={model_out!r}."
                ),
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="target_domain_output_domain",
            message=(
                f"model.target_domain={target_domain!r} overrides the registered "
                f"output_domain={model_out!r} for model_type={model_type!r}. "
                "target_domain is Priority-1 in infer_output_domain and drives "
                "needs_ifft_for_visualization, so this forces a spurious (I)FFT "
                "on the prediction → k-space-rendered-as-image (E-VIZ2)."
            ),
            severity="error",
            category="target_domain_output_domain",
            yaml_keys=["model.target_domain", "model.model_type"],
            fix_hint=(
                f"Set model.target_domain to {model_out!r} (match the registered "
                "output domain) or drop the key (the registry capability is the "
                "SSOT). Only override target_domain when the arm genuinely emits a "
                "different domain than the model registration declares."
            ),
        )
