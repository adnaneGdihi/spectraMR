"""Namespace axis + model channel parity."""

from spectramr.config.schemas.child_node import child_type
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import model_registry


class NamespaceAxisHealthChecks:
    """Namespace axis + model channel parity."""

    def check_namespace_axis(self, config: TrainingSettings) -> HealthCheckResult:
        """Tier-1: reject cross-axis token reuse under ``model.model_type``.

        The original deletion ledger (commit d8ccb8452) found training_mode
        tokens (``gan``), dataset-type tokens (``dicom_series``, ``2d_stack``),
        strategy keys (``test_time_adaptation_strategy``), and block names
        (``photonic_fft``, ``sparse_transformer``) misfiled as ``model_type``.
        Re-adding those as models is what made the v6.0 schema drift. This
        check fires ONLY when the name fails to resolve as a model but DOES
        resolve on another axis — giving a precise fix hint instead of the
        generic "NOT FOUND in registry". A name that resolves as a model is
        always accepted (so legitimate models that happen to share a string
        with a block are never blocked).
        """
        self._lazy_load_registries()
        model_type = config.model.model_type
        if not model_type:
            return HealthCheckResult(
                passed=True,
                check_name="namespace_axis",
                message="no model_type to lint",
                severity="info",
            )

        # If it resolves as a model, it is correctly filed — never flag.
        try:
            MODEL_REGISTRY = model_registry(populate="if_empty")  # noqa: N806
            resolves_as_model = model_type in MODEL_REGISTRY or model_type in self._model_registry
        except Exception:
            resolves_as_model = model_type in self._model_registry
        if resolves_as_model:
            return HealthCheckResult(
                passed=True,
                check_name="namespace_axis",
                message=f"model_type='{model_type}' resolves as a model",
                severity="info",
            )

        # Explicitly-rejected aspirational names (Phase 4) get the curated
        # rejection rationale as the fix hint.
        try:
            from spectramr.models.registry_rejected import REJECTED_NAMES

            if model_type in REJECTED_NAMES:
                return HealthCheckResult(
                    passed=False,
                    check_name="namespace_axis",
                    message=(
                        f"model_type='{model_type}' is a rejected aspirational "
                        f"name: {REJECTED_NAMES[model_type]}"
                    ),
                    severity="error",
                    yaml_keys=["model.model_type"],
                    category="namespace_axis",
                    fix_hint=(
                        f"'{model_type}' was rejected ({REJECTED_NAMES[model_type]}). "
                        "Pick an implemented model_type or file a real "
                        "implementation under a specific paper's name."
                    ),
                )
        except Exception:
            pass

        # Assemble the foreign-axis token sets (best effort; each guarded).
        training_modes = {
            "gan",
            "diffusion",
            "vae",
            "vqvae",
            "reconstruction",
            "ssl",
            "cyclegan",
            "domain_adaptation",
            "flow_matching",
            "generative",
            "adversarial_robustness",
        }
        strategy_tokens = set(self._strategy_registry or set())
        dataset_tokens: set[str] = set()
        try:
            from spectramr.config.schemas.enums import DatasetType

            dataset_tokens = {str(getattr(m, "value", m)) for m in DatasetType}
        except Exception:
            pass
        block_tokens: set[str] = set()
        try:
            from spectramr.models.blocks import BLOCK_REGISTRY

            block_tokens = set(BLOCK_REGISTRY.keys())
        except Exception:
            pass

        axis_hits = []
        if model_type in training_modes:
            axis_hits.append("training.training_mode")
        if model_type in strategy_tokens:
            axis_hits.append("training.strategy_class / training.training_mode")
        if model_type in dataset_tokens:
            axis_hits.append("data.dataset_type")
        if model_type in block_tokens:
            axis_hits.append("model.model_kwargs (block name, not a model)")

        if axis_hits:
            return HealthCheckResult(
                passed=False,
                check_name="namespace_axis",
                message=(
                    f"model_type='{model_type}' is a {', '.join(axis_hits)} token "
                    f"misfiled under model.model_type"
                ),
                severity="error",
                yaml_keys=["model.model_type"],
                category="namespace_axis",
                fix_hint=(
                    f"'{model_type}' belongs to another config axis. Move it to "
                    f"the correct field: {', '.join(axis_hits)}."
                ),
            )
        # Unresolved but not a known foreign token → leave to model_registry.
        return HealthCheckResult(
            passed=True,
            check_name="namespace_axis",
            message=f"model_type='{model_type}' not a known foreign-axis token",
            severity="info",
        )

    def check_complex_unet_even_channels(self, config: TrainingSettings) -> HealthCheckResult:
        """Backbones that operate on real/imag-stacked complex tensors require even ``in_channels``."""
        model = getattr(config, "model", None)
        if model is None:
            return HealthCheckResult(
                passed=True,
                check_name="complex_unet_even_channels",
                message="No model section.",
                severity="info",
            )
        kwargs = getattr(model, "model_kwargs", None) or {}
        backbone = child_type(kwargs, "backbone", "") if isinstance(kwargs, dict) else ""
        complex_backbones = {"complex_unet", "diff_varnet", "diff_varnet_kan"}
        if backbone not in complex_backbones:
            return HealthCheckResult(
                passed=True,
                check_name="complex_unet_even_channels",
                message=f"Backbone {backbone!r} does not require even channels.",
                severity="info",
            )
        in_ch = getattr(model, "in_channels", None)
        if in_ch is None or int(in_ch) % 2 == 0:
            return HealthCheckResult(
                passed=True,
                check_name="complex_unet_even_channels",
                message=f"in_channels={in_ch} is even (real/imag-paired).",
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="complex_unet_even_channels",
            message=(
                f"Backbone {backbone!r} expects real/imag-stacked input "
                f"(even number of channels), got in_channels={in_ch}."
            ),
            severity="error",
            category="channel_mismatch",
            yaml_keys=["model.in_channels", "model.model_kwargs.backbone_type"],
            fix_hint=(
                "Use an even in_channels (e.g. 2 for 1 complex coil, "
                "8 for 4 SVD-compressed virtual coils)."
            ),
        )
