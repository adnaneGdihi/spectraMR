"""Pre_model chain fold (+ #4209 pre_loss_target)."""

from typing import Any

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.coil_plan import coil_mode_of
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating


class AdapterChainHealthChecks:
    """Pre_model chain fold (+ #4209 pre_loss_target)."""

    def check_adapter_chain_channel_resolution(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Apply known ``adapters.pre_model`` effects, then compare to ``in_channels``.

        Returns one of:

        - ``info`` (passed): no pre_model chain, or chain ends at a
          shape that matches ``model.in_channels``.
        - ``error`` (passed=False, severity="error"): chain is fully
          known but ends at a shape that DIFFERS from
          ``model.in_channels``. This is the runtime [DomainMismatch]
          regression that escapes the round-4 F7 warning.
        - ``info`` with note: chain contains at least one unknown
          adapter name — the round-4 F7 transparency warning
          (``check_channel_audit_assumptions``) carries that case.
        """
        check_name = "adapter_chain_channel_resolution"
        adapters = getattr(config, "adapters", None)
        pre_model_chain = getattr(adapters, "pre_model", None) if adapters is not None else None
        if not pre_model_chain:
            return HealthCheckResult(
                True,
                check_name,
                "no adapters.pre_model chain declared",
                "info",
            )

        model = getattr(config, "model", None)
        data = getattr(config, "data", None)
        if model is None or data is None:
            return HealthCheckResult(
                True,
                check_name,
                "no model/data block — chain effect not derivable",
                "info",
            )

        in_channels = getattr(model, "in_channels", None)
        if in_channels is None:
            return HealthCheckResult(
                True,
                check_name,
                "model.in_channels unset — chain effect not derivable",
                "info",
            )

        # Models whose strategy concatenates an extra reference / conditioning
        # tensor (S-maps, HF reference, paired contrast) at runtime legitimately
        # declare an in_channels LARGER than the adapter-chain output — the concat
        # is invisible to the static chain walk. Skip them here, mirroring the
        # domain_alignment in_channels exemption for the same model sets.
        model_type = getattr(model, "model_type", None)
        if self._expects_input_concat(model) or self._is_paired_contrast(config, model_type):
            return HealthCheckResult(
                True,
                check_name,
                (
                    f"model_type={model_type!r} concatenates a runtime "
                    f"conditioning tensor onto the input — static pre_model "
                    f"channel resolution skipped (matches the domain_alignment "
                    f"in_channels exemption)."
                ),
                "info",
            )

        # Derive the chain's input channel count from coil_processing_mode +
        # dataset_type. Reuse the existing helper for SSOT.
        coil_mode = coil_mode_of(data)
        dataset_type = getattr(data, "dataset_type", None)
        num_virtual_coils = getattr(getattr(data, "coils", None), "num_virtual_coils", None)
        expected_input, reason = self._derive_expected_channels(
            coil_mode=coil_mode,
            dataset_type=dataset_type,
            num_virtual_coils=num_virtual_coils,
            in_channels=in_channels,
            stacked_combine=getattr(getattr(data, "pairing", None), "stacked_combine", "joint"),
        )
        if expected_input is None:
            return HealthCheckResult(
                True,
                check_name,
                (
                    f"pre_model chain present but pre-chain channel "
                    f"count cannot be derived statically ({reason}). "
                    f"Static derivation deferred — see round-4 F7 "
                    f"warning."
                ),
                "info",
            )

        # Walk the chain. If ANY adapter name is unknown, fall back to
        # round-4 F7 transparency (already emitted as a warning by
        # ``check_channel_audit_assumptions``).
        step_names = [getattr(step, "name", None) for step in pre_model_chain]
        unknown = [n for n in step_names if n not in self._ADAPTER_CHANNEL_EFFECTS]
        if unknown:
            return HealthCheckResult(
                True,
                check_name,
                (
                    f"pre_model chain contains adapter(s) {unknown!r} not in "
                    f"the F7-Hoist known-effect set "
                    f"{sorted(self._ADAPTER_CHANNEL_EFFECTS)}. "
                    f"Static channel resolution deferred — see "
                    f"round-4 F7 warning."
                ),
                "info",
            )
        current_channels, adapter_trail = self._fold_pre_model_channels(step_names, expected_input)

        # All adapters are known — compare final shape to model.in_channels.
        if current_channels == in_channels:
            return HealthCheckResult(
                True,
                check_name,
                (
                    f"adapter chain resolves cleanly: "
                    f"data={expected_input}ch → "
                    f"{' → '.join(adapter_trail)} matches "
                    f"model.in_channels={in_channels}."
                ),
                "info",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"adapter chain mismatch: data starts at "
                f"{expected_input}ch ({reason}); after "
                f"{' → '.join(adapter_trail)} the model receives "
                f"{current_channels}ch, but model.in_channels="
                f"{in_channels}. This will raise [DomainMismatch] at "
                f"the first training step."
            ),
            "error",
            category="adapter_chain_channel_mismatch",
            yaml_keys=[
                "adapters.pre_model",
                "model.in_channels",
                "data.coil_processing_mode",
            ],
            fix_hint=(
                f"Either change model.in_channels to "
                f"{current_channels}, or rework the adapters.pre_model "
                f"chain so the final shape matches "
                f"model.in_channels={in_channels}. Reference: "
                f"src/data/adapters/channels.py for adapter semantics."
            ),
        )

    @staticmethod
    def _declares_pre_loss_target(config: Any) -> bool:
        return bool(getattr(getattr(config, "adapters", None), "pre_loss_target", None))

    def check_pre_loss_target_channel_resolution(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Fold ``adapters.pre_loss_target`` over the loader's width, then compare to ``out_channels``.

        ``base.train_step`` applies the chain to the target and raises ``[DomainMismatch]``
        when the result is not ``model.out_channels`` wide, unless the strategy's
        ``target_width_guard_deferral`` names a reason. This check reads that same predicate
        and the same channel walk as ``adapter_chain_channel_resolution``, and errors only
        when every input to the fold is known; anything undecidable is ``info``.
        """
        check_name = "pre_loss_target_channel_resolution"

        def skip(reason: str) -> HealthCheckResult:
            return HealthCheckResult(True, check_name, reason, "info")

        if not self._declares_pre_loss_target(config):
            return skip("no adapters.pre_loss_target chain declared")
        model = getattr(config, "model", None)
        data = getattr(config, "data", None)
        out_channels = getattr(model, "out_channels", None)
        if data is None or out_channels is None:
            return skip("no data block or model.out_channels — target width not derivable")

        from spectramr.domain.exceptions import ConfigurationError

        strategy_cls, error = strategy_class_tolerating(config, tolerate=(ConfigurationError,))
        if error is not None:
            return skip(f"strategy unresolved ({error}); n/a.")
        if not strategy_cls.reaches_base_width_guard():
            return skip(
                f"{strategy_cls.__name__} overrides train_step without delegating to "
                "base.train_step on every path, so the base width guard is not its step"
            )
        deferral = strategy_cls.target_width_guard_deferral(config)
        if deferral is not None:
            return skip(f"the target width guard defers: {deferral}")
        if self._is_paired_contrast(config, getattr(model, "model_type", None)):
            return skip("paired-contrast target: width depends on which contrast is scored")

        coils = getattr(data, "coils", None)
        expected, reason = self._derive_expected_channels(
            coil_mode=coil_mode_of(data),
            dataset_type=getattr(data, "dataset_type", None),
            num_virtual_coils=getattr(coils, "num_virtual_coils", None),
            in_channels=getattr(model, "in_channels", None),
            stacked_combine=getattr(getattr(data, "pairing", None), "stacked_combine", "joint"),
        )
        if expected is None:
            return skip(f"loader target width not derivable statically ({reason})")
        names = [getattr(step, "name", None) for step in config.adapters.pre_loss_target]
        folded = self._fold_pre_model_channels(names, expected)
        if folded is None:
            unknown = sorted({str(n) for n in names if n not in self._ADAPTER_CHANNEL_EFFECTS})
            return skip(f"pre_loss_target names adapter(s) {unknown} with no known channel effect")
        width, trail = folded
        if width == out_channels:
            return skip(
                f"target resolves to {width}ch ({expected}ch → {' → '.join(trail)}) "
                f"= model.out_channels"
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"the loss target is {width}ch after adapters.pre_loss_target "
                f"({expected}ch, {reason}; {' → '.join(trail)}), but model.out_channels="
                f"{out_channels} and {strategy_cls.__name__} runs base.train_step's width "
                "guard: [DomainMismatch] at the first training step."
            ),
            "error",
            category="adapter_chain_channel_mismatch",
            yaml_keys=["adapters.pre_loss_target", "model.out_channels"],
            fix_hint=(
                f"Set model.out_channels: {width}, or end adapters.pre_loss_target at a "
                f"{out_channels}-channel step."
            ),
        )

    def check_input_is_inverted_once(self, config: TrainingSettings) -> HealthCheckResult:
        """Error when the shared input step and ``adapters.pre_model`` both apply ``ifft2c``."""
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.infrastructure.training.utils.input_conversion import (
            declared_second_inverse,
            pre_model_consumes_kspace,
        )

        check_name = "input_is_inverted_once"
        if not pre_model_consumes_kspace(config):
            return HealthCheckResult(True, check_name, "no pre_model step reads k-space", "info")
        strategy_cls, error = strategy_class_tolerating(config, tolerate=(ConfigurationError,))
        if error is not None:
            return HealthCheckResult(
                True, check_name, f"strategy unresolved ({error}); n/a.", "info"
            )
        message = declared_second_inverse(config, strategy_cls)
        if message is None:
            return HealthCheckResult(True, check_name, "the input is converted once", "info")
        return HealthCheckResult(
            False,
            check_name,
            message,
            "error",
            category="double_inverse_fft",
            yaml_keys=[
                "adapters.pre_model",
                "physics.coil_processing.output.channels",
                "model.input_type",
            ],
        )
