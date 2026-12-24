"""Domain alignment: the check and its preconditions."""

from spectramr.config.schemas.physics import subvoxel_input_channels
from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.coil_plan import coil_mode_of
from spectramr.infrastructure.validation.config_health.domain_alignment_width import Finding
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class DomainAlignmentHealthChecks:
    """Model channel counts against the data pipeline's output."""

    def check_domain_alignment(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Validate model channel counts against data pipeline output.

        This pre-flight check catches DomainMismatch errors BEFORE the
        expensive model + data pipeline are instantiated, by computing
        the expected channel count from the data configuration and
        comparing it to model.in_channels / model.out_channels.

        Channel mapping rules (as the data
        layer's coil processing produces them):

        | coil_processing_mode | dataset_type | Expected channels          |
        |----------------------|--------------|----------------------------|
        | rss                  | kspace       | 2 (real + imaginary)       |
        | rss                  | image*       | 1 (real magnitude)         |
        | rss_image            | any          | 1 (RSS magnitude image)    |
        | magnitude            | any          | 1 (real magnitude)         |
        | svd                  | kspace       | 2 * num_virtual_coils      |
        | svd                  | image*       | 2 * num_virtual_coils      |
        | flatten              | kspace       | 2 * num_physical_coils     |
        | none                 | kspace       | depends on file (skipped)  |
        | (any)                | synthetic    | depends on generator       |

        * "image" includes `image`, `nifti`, `nifti_paired`, `dicom`,
          `contrast_aware_paired` — every dataset_type whose loader
          materialises the *image-domain* key (not the `kspace` key).
          ``_apply_coil_processing`` switches on that runtime flag, so
          the audit must mirror it from the config to stay correct.
        """
        findings = self._domain_alignment_findings(config)
        return [HealthCheckResult(check_name="domain_alignment", **kw) for kw in findings]

    def _domain_alignment_findings(self, config: TrainingSettings) -> list[Finding]:
        if not config.data or not config.model:
            return []

        coil_mode = coil_mode_of(config.data)
        dataset_type = config.data.dataset_type
        in_channels = config.model.in_channels
        out_channels = config.model.out_channels
        target_channels = config.data.domain.target_channels
        model_type = config.model.model_type or ""

        if in_channels is None:
            return []  # Cannot validate without explicit in_channels

        early = self._alignment_preconditions(config, model_type, in_channels, out_channels)
        if early is not None:
            return early
        width = self._alignment_expected_width(config, model_type, in_channels, out_channels)
        stack = self._alignment_synthesised_stack(config, in_channels)
        if stack is not None:
            return stack
        width = self._alignment_real_stacked(config, width)
        if width.expected is None:
            return self._alignment_underivable(
                coil_mode, dataset_type, width, in_channels, out_channels
            )
        findings, stop = self._alignment_in_channels(config, model_type, in_channels, width)
        if stop:
            return findings
        findings += self._alignment_out_channels(config, model_type, out_channels, width)
        findings += self._alignment_target_channels(coil_mode, target_channels, width)
        return findings

    def _alignment_preconditions(
        self, config: TrainingSettings, model_type: str, in_channels: int, out_channels: int | None
    ) -> list[Finding] | None:
        results: list[Finding] = []
        # 1-D sequence / navigator encoders (e.g. ``nav_encoder_1d`` in the
        # IB-VF arm) consume a 1-D signal the *strategy* extracts from the 2-D
        # acquisition (the DC k-space navigator m(t)=y(0,t)), NOT the coil
        # image — so in_channels is the navigator's channel count (2 = Re/Im)
        # and out_channels its latent dim, neither tied to the coil count. The
        # coil-channel math below does not apply. (smoke_audit_20260526 / F9)
        from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

        try:
            rank = resolve_model_spatial_dims(config.model)
        except ValueError as exc:
            # The rank the run builds is the registry's; a YAML rank it cannot run is the finding.
            results.append(
                {
                    "passed": False,
                    "message": str(exc),
                    "severity": "error",
                    "yaml_keys": ["model.spatial_dims", "model.model_type"],
                }
            )
            return results
        if rank == 1:
            results.append(
                {
                    "passed": True,
                    "message": f"model.spatial_dims=1 → 1-D sequence/navigator encoder "
                    f"'{model_type}'; the training strategy extracts a 1-D "
                    f"signal from the 2-D acquisition, so coil-channel "
                    f"alignment is not applicable (in_channels={in_channels}, "
                    f"out_channels={out_channels}).",
                    "severity": "info",
                }
            )
            return results

        # A coordinate network (kspace_inr's SIREN) is fed (k_x, k_y) by its strategy and
        # emits per-coil k-space; neither side is the loader's channel count.
        if getattr(self._resolve_strategy_class(config), "model_input_is_coordinates", False):
            results.append(
                {
                    "passed": True,
                    "message": f"the strategy feeds '{model_type}' k-space coordinates, so coil-channel "
                    f"alignment is not applicable (in_channels={in_channels}, "
                    f"out_channels={out_channels}).",
                    "severity": "info",
                }
            )
            return results
        return None

    def _alignment_synthesised_stack(
        self, config: TrainingSettings, in_channels: int
    ) -> list[Finding] | None:
        results: list[Finding] = []
        # Multi-acquisition strategies never feed the loaded batch to the
        # generator: they SYNTHESISE an acquisition stack whose width comes from
        # ``physics.multi_acquisition``, so the coil arithmetic above describes a
        # tensor the model never sees. Before 2026-07-26 these arms happened to
        # sit on ``coil_processing_mode: none`` + ``dataset_type: kspace``, where
        # the count is file-dependent and the check skipped; moving them to an
        # image dataset made it derive 1 and reject a correct in_channels of 24.
        #
        # Checking the RIGHT quantity beats skipping: for ``subvoxel_sr`` the
        # contract is n_frames frames + 2n shift-conditioning maps, plus n more
        # when the fiducial is fed to the model — the same arithmetic the
        # strategy raises on at setup, now caught at audit time instead.
        _training_cfg = getattr(config, "training", None)
        _strategy = getattr(_training_cfg, "strategy_class", None) or ""
        macq = getattr(getattr(config, "physics", None), "multi_acquisition", None)
        if (
            isinstance(_strategy, str)
            and any(m in _strategy for m in self._SYNTHESISED_STACK_STRATEGY_MARKERS)
            and macq is not None
            and getattr(macq, "enabled", False)
        ):
            if getattr(macq, "method", None) == "subvoxel_sr":
                per_frame = 4 if getattr(macq, "marker_channels", False) else 3
                psf_on = bool(getattr(getattr(macq, "forward_psf", None), "enabled", False))
                expected = subvoxel_input_channels(macq)
                passed = in_channels == expected
                results.append(
                    {
                        "passed": passed,
                        "message": f"subvoxel_sr synthesises {macq.n_frames} frames + "
                        f"{2 * macq.n_frames} shift maps"
                        + (f" + {macq.n_frames} fiducial frames" if per_frame == 4 else "")
                        + (" + 1 forward-PSF channel" if psf_on else "")
                        + f" = {expected} channels; model.in_channels="
                        f"{in_channels}. The coil pipeline does not set this "
                        "width — the strategy does.",
                        "severity": "info" if passed else "error",
                    }
                )
                return results
            results.append(
                {
                    "passed": True,
                    "message": f"training strategy '{_strategy.rsplit('.', 1)[-1]}' "
                    f"synthesises the model input for method "
                    f"'{getattr(macq, 'method', None)}', so in_channels="
                    f"{in_channels} is decoupled from the coil pipeline; "
                    "skipping the coil-channel comparison.",
                    "severity": "info",
                }
            )
            return results
        return None
