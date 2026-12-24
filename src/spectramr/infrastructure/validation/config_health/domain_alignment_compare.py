"""Domain alignment: comparing the model's channels with the derived width."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.domain_alignment_width import (
    ExpectedWidth,
    Finding,
)


class DomainAlignmentComparisonSupport:
    """In, out and target channel comparisons for ``check_domain_alignment``."""

    def _alignment_in_channels(
        self, config: TrainingSettings, model_type: str, in_channels: int, width: ExpectedWidth
    ) -> tuple[list[Finding], bool]:
        results: list[Finding] = []
        expected_channels = width.expected
        reason = width.reason
        # F-DOMAIN-ADAPTER-FOLD / 2026-05-20 — if the YAML declares a
        # ``pre_model`` adapter chain composed entirely of adapters
        # whose channel transforms are known to ``_ADAPTER_CHANNEL_EFFECTS``,
        # we can fold the chain and compare the FOLDED output to
        # ``in_channels``. Without this, the F-FNO-OUTCHAN YAML (which
        # bridges 1-ch image → 2-ch interleaved-complex via
        # ``fft_image_to_kspace + complex_to_real_imag_interleave``)
        # would fire a domain_alignment error even though the chain
        # resolves cleanly (caught by ``check_adapter_chain_channel_resolution``).
        adapter_resolved_channels: int | None = None
        adapters_block = getattr(config, "adapters", None)
        pre_model_chain = (
            list(getattr(adapters_block, "pre_model", []) or [])
            if adapters_block is not None
            else []
        )
        if pre_model_chain and expected_channels is not None:
            chain_names = [getattr(step, "name", None) for step in pre_model_chain]
            chain_names = [n for n in chain_names if n]
            folded = self._fold_pre_model_channels(chain_names, expected_channels)
            if chain_names and folded is not None:
                adapter_resolved_channels = folded[0]

        # Validate in_channels against expected. Skip the strict check for
        # models whose strategy concatenates a runtime conditioning tensor
        # onto the input — the audit can't see that concat, so a literal
        # equality check would always fire.
        if self._expects_input_concat(getattr(config, "model", None)):
            results.append(
                {
                    "passed": True,
                    "message": f"model.in_channels={in_channels} not strictly checked: "
                    f"model_type='{model_type}' concatenates a runtime "
                    f"conditioning tensor (reference / sensitivity maps) "
                    f"onto the input, which the static audit cannot see. "
                    f"Resolved per-arm from model_kwargs, not from "
                    f"model_type alone (#1387).",
                    "severity": "info",
                }
            )
        elif adapter_resolved_channels is not None:
            # Trust the adapter-folded count.
            in_ok = in_channels == adapter_resolved_channels
            results.append(
                {
                    "passed": in_ok,
                    "message": f"model.in_channels={in_channels} "
                    f"{'matches' if in_ok else 'MISMATCHES'} "
                    f"adapter-folded expected={adapter_resolved_channels} "
                    f"(data={expected_channels} → pre_model chain → "
                    f"{adapter_resolved_channels})",
                    "severity": "error" if not in_ok else "info",
                }
            )
            # Also relax the out_channels check: the declared ``out_channels``
            # is the model's emitted width, not the loss-side width.
            return results, True
        else:
            in_ok = in_channels == expected_channels
            results.append(
                {
                    "passed": in_ok,
                    "message": f"model.in_channels={in_channels} "
                    f"{'matches' if in_ok else 'MISMATCHES'} "
                    f"expected={expected_channels} ({reason})",
                    "severity": "error" if not in_ok else "info",
                }
            )

        return results, False

    def _alignment_out_channels(
        self,
        config: TrainingSettings,
        model_type: str,
        out_channels: int | None,
        width: ExpectedWidth,
    ) -> list[Finding]:
        results: list[Finding] = []
        expected_channels = width.expected
        reason = width.reason
        single_contrast_channels = width.single_contrast
        paired_contrast_doubled = width.paired_contrast_doubled
        input_concat_doubled = width.input_concat_doubled
        # Validate out_channels (typically matches in_channels for reconstruction)
        if out_channels is not None:
            if self._declares_pre_loss_target(config):
                results.append(
                    {
                        "passed": True,
                        "message": f"model.out_channels={out_channels} not checked here: the "
                        "adapters.pre_loss_target chain sets the target width, which "
                        "pre_loss_target_channel_resolution folds",
                        "severity": "info",
                    }
                )
            elif model_type in self._OUT_CHANNELS_INDEPENDENT_MODELS:
                results.append(
                    {
                        "passed": True,
                        "message": f"model.out_channels={out_channels} not checked: "
                        f"model_type='{model_type}' declares its own out-channel "
                        f"semantics",
                        "severity": "info",
                    }
                )
            elif self._strategy_predicts_distribution_params(config):
                results.append(
                    {
                        "passed": True,
                        "message": f"model.out_channels={out_channels} not checked: the strategy "
                        "declares a distribution head (predicts_distribution_params) "
                        "and reduces it to the point estimate itself",
                        "severity": "info",
                    }
                )
            else:
                out_ok = out_channels == expected_channels
                # Paired-contrast: a model may emit just the *target*
                # contrast (single-contrast count) instead of the full
                # paired tensor — both are legitimate. Accept either.
                if (
                    not out_ok
                    and (paired_contrast_doubled or input_concat_doubled)
                    and out_channels == single_contrast_channels
                ):
                    out_ok = True
                results.append(
                    {
                        "passed": out_ok,
                        "message": f"model.out_channels={out_channels} "
                        f"{'matches' if out_ok else 'MISMATCHES'} "
                        f"expected={expected_channels} ({reason})",
                        "severity": "error" if not out_ok else "info",
                    }
                )

        return results

    @staticmethod
    def _alignment_target_channels(
        coil_mode: str, target_channels: int | None, width: ExpectedWidth
    ) -> list[Finding]:
        results: list[Finding] = []
        expected_channels = width.expected
        reason = width.reason
        single_contrast_channels = width.single_contrast
        paired_contrast_doubled = width.paired_contrast_doubled
        # Validate target_channels if present
        if target_channels is not None:
            tgt_ok = target_channels == expected_channels
            # ``target_channels: 1`` is the standard fastMRI RSS-magnitude
            # reference convention: regardless of how the model emits its
            # prediction (k-space or image, multi-coil or virtual coils),
            # the validation/loss target is a 1-ch magnitude image
            # produced by RSS-combining the multi-coil ground truth.
            # Strategies (kspace_cold_diffusion, varnet, etc.) handle
            # the model-output → 1-ch RSS reduction internally before
            # the loss compare. Accepting this for any coil-encoding
            # mode (rss, svd, flatten) treats it as the convention it
            # actually is, not a misconfiguration.
            if (
                not tgt_ok
                and coil_mode in ("rss", "rss_image", "magnitude", "svd", "flatten")
                and target_channels == 1
            ):
                tgt_ok = True
            # Paired-contrast: ``target_channels`` typically points at the
            # target-contrast slice of the [source||target] tensor (e.g.
            # cross-contrast cold diffusion with target_channels=8 in a
            # 16-channel tensor → loss on target contrast only).
            if (
                not tgt_ok
                and paired_contrast_doubled
                and target_channels == single_contrast_channels
            ):
                tgt_ok = True
            results.append(
                {
                    "passed": tgt_ok,
                    "message": f"data.domain.target_channels={target_channels} "
                    f"{'matches' if tgt_ok else 'MISMATCHES'} "
                    f"expected={expected_channels} ({reason})",
                    "severity": "warning" if not tgt_ok else "info",
                }
            )

        return results
