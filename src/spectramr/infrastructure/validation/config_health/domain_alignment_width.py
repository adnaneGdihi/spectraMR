"""Domain alignment: the loader width the model has to meet."""

from dataclasses import dataclass, replace
from typing import Any

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.coil_plan import coil_mode_of

Finding = dict[str, Any]


@dataclass(frozen=True)
class ExpectedWidth:
    """The loader width after every widening, and how each step got there."""

    expected: int | None
    single_contrast: int | None
    reason: str
    paired_contrast_doubled: bool
    input_concat_doubled: bool


class DomainAlignmentWidthSupport:
    """Expected-width derivation for ``check_domain_alignment``."""

    def _alignment_expected_width(
        self, config: TrainingSettings, model_type: str, in_channels: int, out_channels: int | None
    ) -> ExpectedWidth:
        coil_mode = coil_mode_of(config.data)
        dataset_type = config.data.dataset_type
        # Compute expected channel count from data pipeline config.
        # `expected_channels is None` means the count cannot be derived
        # statically (synthetic data, raw passthrough, file-dependent
        # coil count) — emit an info-severity result and skip the
        # match check rather than guess.
        expected_channels, reason = self._derive_expected_channels(
            coil_mode=coil_mode,
            dataset_type=dataset_type,
            num_virtual_coils=config.data.coils.num_virtual_coils,
            in_channels=in_channels,
            stacked_combine=config.data.pairing.stacked_combine,
        )

        svd_width = coil_mode == "svd" and expected_channels is not None
        if svd_width and self._channels_per_virtual_coil(model_type) == 1:  # ty: ignore[missing-attribute]
            expected_channels //= 2
            reason = f"{reason}; '{model_type}' counts complex coils: {expected_channels}"

        # Paired-contrast fusion models consume both source + target
        # contrasts in one tensor (M4Raw cross-contrast loader cats them
        # along the coil axis when ``single_contrast=false``), so the
        # expected per-sample channel count is doubled.
        paired_contrast_doubled = False
        single_contrast_channels = expected_channels
        if (
            expected_channels is not None
            and self._is_paired_contrast(config, model_type)
            # Retained as the ``universal_multitask_dual`` clause: the predicate
            # folds ``single_contrast`` in for ``kspace_cold_diffusion`` only, so
            # u_m_d keeps exactly the condition it had before #1387.
            and not config.data.pairing.single_contrast
        ):
            paired_contrast_doubled = True
            expected_channels = expected_channels * 2
            reason = (
                f"{reason}; doubled to {expected_channels} for "
                f"paired-contrast model '{model_type}' "
                f"(single_contrast=false → source+target concatenated)"
            )

        # A conditional diffusion arm concatenates the measurement onto the noised
        # target (``training.diffusion.condition_on_input: true``,
        # ``DiffusionTrainingStrategy._maybe_condition_on_input``; a no-op for cold
        # and latent diffusion), so the model's INPUT is twice the loaded width
        # while its output stays the target width. hilbert_mamba/exp_hm_09 declared
        # in_channels=2 for a 1-channel loader and was rejected (2026-09-03).
        input_concat_doubled = False
        if expected_channels is not None and self._conditions_on_input(config):
            input_concat_doubled = True
            expected_channels = expected_channels * 2
            reason = (
                f"{reason}; doubled to {expected_channels} for the input because "
                "training.diffusion.condition_on_input=true concatenates the "
                "measurement onto the noised target (output stays "
                f"{single_contrast_channels})"
            )

        # The conditional alpha-stable denoiser feeds [y, x_t, log sigma_t].
        levy_cfg = getattr(getattr(config, "training", None), "levy_denoising", None)
        if expected_channels is not None and levy_cfg is not None:
            widened = levy_cfg.denoiser_in_channels(expected_channels, out_channels or 1)
            reason = (
                f"{reason}; widened to {widened} for the input because "
                "training.levy_denoising feeds [y, x_t, log sigma_t] (output stays "
                f"{single_contrast_channels})"
            )
            expected_channels = widened
            input_concat_doubled = True

        return ExpectedWidth(
            expected=expected_channels,
            single_contrast=single_contrast_channels,
            reason=reason,
            paired_contrast_doubled=paired_contrast_doubled,
            input_concat_doubled=input_concat_doubled,
        )

    def _alignment_real_stacked(
        self, config: TrainingSettings, width: ExpectedWidth
    ) -> ExpectedWidth:
        expected_channels = width.expected
        reason = width.reason
        # VF-family strategies real-stack a 1-channel complex magnitude into 2
        # real channels before the generator (see
        # virtual_fiducial_strategy._forward_model). A naive count would expect
        # 1 (rss_image) and reject the correct in_channels=2 at audit time —
        # turning a runtime DomainMismatch crash into an audit skip. Guarded on
        # ``expected_channels == 1`` so svd VF arms (already 2*N real) are
        # unaffected.
        strategy_cls = self._resolve_strategy_class(config)
        if expected_channels == 1 and getattr(strategy_cls, "synthesises_model_input", False):
            expected_channels = 2
            reason = (
                f"{reason}; doubled to 2 because the training strategy "
                f"'{strategy_cls.__name__}' real-stacks the complex "
                f"magnitude (1 complex → 2 real channels) before the generator"
            )
        return replace(width, expected=expected_channels, reason=reason)

    @staticmethod
    def _alignment_underivable(
        coil_mode: str,
        dataset_type: str,
        width: ExpectedWidth,
        in_channels: int,
        out_channels: int | None,
    ) -> list[Finding]:
        results: list[Finding] = []
        reason = width.reason
        results.append(
            {
                "passed": True,
                "message": f"{reason} (in_channels={in_channels}, out_channels={out_channels})",
                "severity": "info",
            }
        )
        # Run the cheap parity check for `flatten` which can be done
        # without knowing the absolute coil count.
        if coil_mode == "flatten" and in_channels % 2 != 0:
            results.append(
                {
                    "passed": False,
                    "message": f"coil_processing_mode='flatten' produces 2*N_coils "
                    f"channels, but in_channels={in_channels} is odd",
                    "severity": "error",
                }
            )
        # `none` + kspace must still have at least 2 channels for complex data.
        # All canonical kspace dataset_type variants must be matched —
        # see ``src/config/schemas/data.py`` for the alias table
        # (kspace, fastmri_kspace, kspace_fastmri, fastmri_knee, m4raw
        # all normalise to k-space input). Matching only the literal
        # ``"kspace"`` would silently let the more common
        # ``"fastmri_kspace"`` slip past this safety check.
        _KSPACE_TYPES = {  # noqa: N806
            "kspace",
            "fastmri_kspace",
            "kspace_fastmri",
            "fastmri_knee",
            "m4raw",
        }
        if coil_mode == "none" and dataset_type in _KSPACE_TYPES and in_channels < 2:
            results.append(
                {
                    "passed": False,
                    "message": f"coil_processing_mode='none' with "
                    f"dataset_type='{dataset_type}' passes raw multi-coil "
                    f"data through, but in_channels={in_channels} is too "
                    f"small (minimum 2)",
                    "severity": "error",
                }
            )
        return results
