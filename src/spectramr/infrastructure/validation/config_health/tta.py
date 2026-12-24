"""TTA adapter-only."""

from typing import Any  # noqa: I001
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class TestTimeAdaptationHealthChecks:
    """TTA adapter-only."""

    def check_tta_adapter_only(self, config: Any) -> HealthCheckResult:
        """Guard: a SPECTRA-TTA config must run the spectra_tta strategy with a
        frozen backbone.

        TTA is the only training-flavoured SPECTRA paradigm and its defensibility
        rests on adapting *only* norm/adapter parameters: freezing the backbone is
        what collapses the train/infer memory multiplier from ``|W|`` to
        ``|W_adapter|`` so adaptation fits the inference datapath (plan §D). This
        check fires when a ``training.spectra_tta`` block is present and asserts
        (a) the strategy actually resolves to spectra_tta, and (b) freeze_backbone
        is not disabled.
        """
        training_cfg = getattr(config, "training", None)
        if training_cfg is None:
            return HealthCheckResult(
                passed=True,
                check_name="tta_adapter_only",
                message="No training config (not applicable).",
                severity="info",
                category="spectra_tta",
            )

        tta_block = getattr(training_cfg, "spectra_tta", None)
        mode = self._paradigm(config)
        strategy_class = getattr(training_cfg, "strategy_class", None) or ""
        selects_tta = (
            tta_block is not None
            or mode == "spectra_tta"
            or "spectra_tta" in strategy_class.lower()
            or "spectratesttimeadaptation" in strategy_class.lower()
        )
        if not selects_tta:
            return HealthCheckResult(
                passed=True,
                check_name="tta_adapter_only",
                message="SPECTRA TTA not configured (not applicable).",
                severity="info",
                category="spectra_tta",
            )

        # (a) the strategy must resolve to spectra_tta
        if not (
            mode == "spectra_tta"
            or "spectra_tta" in strategy_class.lower()
            or "spectratesttimeadaptation" in strategy_class.lower()
        ):
            return HealthCheckResult(
                passed=False,
                check_name="tta_adapter_only",
                message=(
                    "A training.spectra_tta block is present but the strategy does "
                    f"not select the SPECTRA TTA paradigm (training_mode={mode!r}, "
                    f"strategy_class={strategy_class!r})."
                ),
                severity="error",
                category="spectra_tta",
                yaml_keys=[
                    "training.training_mode",
                    "training.strategy_class",
                    "training.spectra_tta",
                ],
                fix_hint=(
                    "Set training_mode: spectra_tta (or strategy_class to the "
                    "SpectraTestTimeAdaptationStrategy path)."
                ),
            )

        # (b) the backbone must stay frozen — that is the bounded-memory guarantee.
        # The block arrives as a plain dict (TrainingStrategyConfigSchema.spectra_tta
        # is an Any passthrough, like tto) OR as a coerced SpectraTTAConfig object,
        # so read both shapes.
        if isinstance(tta_block, dict):
            freeze = tta_block.get("freeze_backbone", True)
        else:
            freeze = getattr(tta_block, "freeze_backbone", True)
        if freeze is False:
            return HealthCheckResult(
                passed=False,
                check_name="tta_adapter_only",
                message=(
                    "training.spectra_tta.freeze_backbone is False: adapting the full "
                    "backbone blows up the train/infer memory multiplier (gradients + "
                    "Adam moments scale with |W|, not |W_adapter|) and will not fit the "
                    "inference datapath."
                ),
                severity="error",
                category="spectra_tta",
                yaml_keys=["training.spectra_tta.freeze_backbone"],
                fix_hint="Set training.spectra_tta.freeze_backbone: true (debug-only when false).",
            )

        return HealthCheckResult(
            passed=True,
            check_name="tta_adapter_only",
            message="SPECTRA TTA configured with a frozen backbone (adapter-only).",
            severity="info",
            category="spectra_tta",
        )
