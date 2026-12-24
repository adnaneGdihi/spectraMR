"""Data<->model capability matrix."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class DataModelCompatHealthChecks:
    """Data<->model capability matrix."""

    def check_data_model_compatibility(self, config: TrainingSettings) -> HealthCheckResult:
        """Cross-check data block ⇆ model registry capabilities.

        Phase 2 of the experiment-spec-card design. Three states:

        - Model unannotated → skip (legacy escape hatch).
        - Annotated and matches data → pass.
        - Annotated and mismatched → declared adapter chain must bridge,
          else error with fix-hint listing candidate adapters.

        Currently checks ``spatial_dims`` and ``input_domain``. Channel
        and complex-tensor checks land alongside the matching adapter
        types in Phase 3.
        """
        # Force-import the adapters package so its concrete adapters
        # register before the chain composer / candidate suggester runs.
        import spectramr.data.adapters  # noqa: F401
        from spectramr.infrastructure.validation.adapter_composition import (
            candidate_adapters_for,
            compose_chain,
            forms_match,
        )
        from spectramr.infrastructure.validation.spec_card import (
            _derive_data_form,
            _derive_model_form,
        )

        data_form = _derive_data_form(config)
        model_form = _derive_model_form(config)

        if not data_form.get("present") or not model_form.get("present"):
            return HealthCheckResult(
                passed=True,
                check_name="data_model_compatibility",
                message="data or model section absent; skipping.",
                severity="info",
            )

        caps = model_form.get("capabilities")
        if caps is None:
            return HealthCheckResult(
                passed=True,
                check_name="data_model_compatibility",
                message=(
                    f"model_type='{model_form.get('model_type')}' is unannotated; "
                    "audit cross-check skipped (legacy escape hatch). Add "
                    "spatial_dims/input_domain to its @register_model decorator "
                    "to enable the strict check."
                ),
                severity="info",
            )

        # 1-D sequence / navigator encoders (caps.spatial_dims == (1,), e.g.
        # ``nav_encoder_1d`` in the IB-VF arm) consume a strategy-extracted 1-D
        # signal (the DC k-space navigator) from the 2-D acquisition; the
        # generic spatial-dims cross-check does not apply. (smoke_audit_20260526)
        if tuple(caps.spatial_dims or ()) == (1,):
            return HealthCheckResult(
                passed=True,
                check_name="data_model_compatibility",
                message=(
                    f"model_type='{model_form.get('model_type')}' is a 1-D "
                    "sequence/navigator encoder (spatial_dims=(1,)); the training "
                    "strategy extracts a 1-D signal from the 2-D acquisition — "
                    "spatial-dims cross-check skipped."
                ),
                severity="info",
            )

        # Build the upstream "what data produces" form and the model's
        # required form.
        upstream = {
            "spatial_dims": data_form.get("spatial_dims"),
            "domain": data_form.get("domain_inferred"),
        }
        required = {
            "spatial_dims": caps.spatial_dims,
            "domain": caps.input_domain,
        }

        # Equivariant Imaging (and the reconstruction-family self-supervised
        # strategies it extends) adjoint k-space to the image domain INTERNALLY
        # via the inherited ``ReconstructionTrainingStrategy._prepare_generator_inputs``
        # (A^* y), so a kspace dataset legitimately feeds an image-domain model
        # without a declared pre_model adapter — declaring one would be inert
        # (pitfall #16), since the strategy re-derives the image from the raw
        # ``measured_kspace`` and never consumes the adapter output. Exempt the
        # kspace→image domain leg; spatial-dims is still cross-checked.
        if (
            (
                self._is_equivariant_imaging_arm(config)
                or self._strategy_feeds_measurement_adjoint(config)
            )
            and str(upstream.get("domain") or "").lower() in {"kspace", "k-space"}
            and str(required.get("domain") or "").lower() == "image"
        ):
            data_sd = upstream.get("spatial_dims")
            caps_sd = tuple(caps.spatial_dims or ())
            if data_sd is None or not caps_sd or data_sd in caps_sd:
                return HealthCheckResult(
                    passed=True,
                    check_name="data_model_compatibility",
                    message=(
                        "The strategy adjoints k-space to image "
                        "internally (A^* on the batch's measurement); the "
                        "kspace→image domain bridge is handled by the strategy "
                        "(a declared pre_model adapter would be inert) — "
                        "domain cross-check skipped."
                    ),
                    severity="info",
                    category="data_model_compatibility",
                )

        # Apply pre_model adapter chain if declared.
        adapters_cfg = getattr(config, "adapters", None)
        chain_names: list[str] = []
        if adapters_cfg is not None:
            chain_names = [
                step.name
                for step in getattr(adapters_cfg, "pre_model", [])
                if getattr(step, "enabled", True)
            ]

        if chain_names:
            chain_result = compose_chain(upstream, chain_names)
            if not chain_result.bridged:
                return HealthCheckResult(
                    passed=False,
                    check_name="data_model_compatibility",
                    message=(
                        f"adapters.pre_model chain {chain_names} is broken: {chain_result.error}"
                    ),
                    severity="error",
                    category="data_model_compatibility",
                    yaml_keys=["adapters.pre_model"],
                )
            upstream_after = chain_result.output_form
        else:
            upstream_after = upstream

        ok, mismatched = forms_match(produced=upstream_after, required=required)
        if ok:
            if chain_names:
                msg = (
                    f"data ⇆ model bridged by adapters.pre_model={chain_names}. "
                    f"Side-effects: {chain_result.side_effects or 'none'}."
                )
            else:
                msg = "data ⇆ model capabilities match (no adapter required)."
            return HealthCheckResult(
                passed=True,
                check_name="data_model_compatibility",
                message=msg,
                severity="info",
            )

        # Hard mismatch and no (or insufficient) adapter chain → error.
        candidates = candidate_adapters_for(
            upstream_form=upstream_after,
            required_form=required,
            hook="pre_model",
        )
        suggest = (
            f"Add adapters.pre_model: [{', '.join(candidates)}] (one of these "
            "single-step bridges fits)."
            if candidates
            else "No registered adapter bridges this gap; either register a new "
            "adapter or change the data/model so capabilities align."
        )
        return HealthCheckResult(
            passed=False,
            check_name="data_model_compatibility",
            message=(
                f"Data form {upstream_after} does not satisfy model "
                f"capabilities {required} (mismatched: {mismatched}). "
                f"Per CLAUDE.md #9 no silent rescue — declare an adapter "
                f"explicitly under `adapters.pre_model:`."
            ),
            severity="error",
            category="data_model_compatibility",
            yaml_keys=[
                "data.sampling.patch_size",
                "data.dataset_type",
                "model.model_type",
                "adapters.pre_model",
            ],
            fix_hint=suggest,
        )
