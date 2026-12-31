"""Coil processing consistency."""

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.coil_plan import coil_plan_of
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class CoilProcessingHealthChecks:
    """Coil processing consistency."""

    # ------------------------------------------------------------------
    # Tier-1 audit checks added 2026-05-04 (per smoke-test postmortem spec)
    # ------------------------------------------------------------------

    def check_coil_processing_consistency(self, config: TrainingSettings) -> HealthCheckResult:
        """Reject invalid ``physics.coil_processing`` combinations at audit time.

        Pushes the runtime ``ValueError`` / ``NotImplementedError`` that the
        coil pipeline would otherwise raise to ``spectramr audit`` time (Tier 0/1),
        so a bad config fails before it consumes GPU (CLAUDE.md pitfall #10 —
        fail at audit, not at training). First failure wins:

        1. ``combine.method == "sense"`` needs estimation enabled with a
           non-``none`` method (SENSE combine requires sensitivity maps).
        2. ``compression.method == "gcc"`` is reserved / not implemented.
        3. ``estimation.method == "file"`` needs ``maps_path``.
        4. ``compression.method == "svd"`` ⇒ ``model.in_channels ==
           2 * num_virtual_coils`` (real+imag per virtual coil), or one per coil for a
           model that counts complex coils; skipped for models that concatenate extra
           channels at runtime and for coordinate networks.
        """
        physics = getattr(config, "physics", None)
        plan = coil_plan_of(getattr(config, "data", None), physics)
        if plan is None or not plan.block_declared:
            return HealthCheckResult(
                passed=True,
                check_name="coil_processing_consistency",
                message="No physics.coil_processing block to validate.",
                severity="info",
            )
        estimation = getattr(getattr(physics, "coil_processing", None), "estimation", None)
        comp_method, comb_method, _, out_ch = plan.axes
        est_method = getattr(estimation, "method", "none")
        est_enabled = getattr(estimation, "enabled", False)

        # 1. SENSE combine needs sensitivity maps.
        if comb_method == "sense" and not (est_enabled and est_method != "none"):
            return HealthCheckResult(
                passed=False,
                check_name="coil_processing_consistency",
                message=(
                    "physics.coil_processing.combine.method='sense' requires "
                    "estimation enabled with a non-'none' method (SENSE combine "
                    "needs sensitivity maps)."
                ),
                severity="error",
                category="coil_processing",
                yaml_keys=[
                    "physics.coil_processing.combine.method",
                    "physics.coil_processing.estimation.enabled",
                    "physics.coil_processing.estimation.method",
                ],
                fix_hint=(
                    "Set estimation.enabled=true and estimation.method to one of "
                    "power_iter/espirit/pinn/rss/file, or use combine.method='rss'."
                ),
            )

        # 2. GCC compression is reserved.
        if comp_method == "gcc":
            return HealthCheckResult(
                passed=False,
                check_name="coil_processing_consistency",
                message=(
                    "physics.coil_processing.compression.method='gcc' is reserved "
                    "but not implemented; the pipeline raises NotImplementedError."
                ),
                severity="error",
                category="coil_processing",
                yaml_keys=["physics.coil_processing.compression.method"],
                fix_hint="Use compression.method='svd' or 'none'.",
            )

        # 3. file estimation needs a maps_path.
        if est_method == "file" and not getattr(estimation, "maps_path", None):
            return HealthCheckResult(
                passed=False,
                check_name="coil_processing_consistency",
                message=(
                    "physics.coil_processing.estimation.method='file' requires "
                    "estimation.maps_path."
                ),
                severity="error",
                category="coil_processing",
                yaml_keys=["physics.coil_processing.estimation.maps_path"],
                fix_hint="Set estimation.maps_path to the precomputed-maps file.",
            )

        # 4. SVD compression ⇒ in_channels == 2*num_virtual_coils (skip models
        #    that concatenate extra channels — smaps / paired contrast).
        model = getattr(config, "model", None)
        model_type = getattr(model, "model_type", None)
        if (
            comp_method == "svd"
            and model is not None
            and not self._expects_input_concat(model)
            and not self._is_paired_contrast(config, model_type)
            and not getattr(
                self._resolve_strategy_class(config), "model_input_is_coordinates", False  # ty: ignore[missing-attribute]
            )
        ):
            in_ch = getattr(model, "in_channels", None)
            nvc = plan.num_virtual_coils
            per_coil = self._channels_per_virtual_coil(model_type)  # ty: ignore[missing-attribute]
            if in_ch is not None and nvc is not None and int(in_ch) != per_coil * int(nvc):
                return HealthCheckResult(
                    passed=False,
                    check_name="coil_processing_consistency",
                    message=(
                        f"compression.method='svd' with num_virtual_coils={nvc} "
                        f"implies model.in_channels=={per_coil * int(nvc)} ({per_coil} per "
                        f"virtual coil for this model), but in_channels={in_ch}."
                    ),
                    severity="error",
                    category="channel_mismatch",
                    yaml_keys=[
                        "physics.coil_processing.compression.num_virtual_coils",
                        "model.in_channels",
                    ],
                    fix_hint=f"Set model.in_channels to {per_coil * int(nvc)}.",
                )

        # 5/6. output-representation consistency. A 'magnitude' output is a single
        # real combined image, so it needs a combine; a 'complex' output keeps
        # coil phase, so it is incompatible with the (real-magnitude) 'rss'
        # combine. (combine='sense' is keep-coils at data-load, so complex is OK.)
        if out_ch == "magnitude" and comb_method == "none":
            return HealthCheckResult(
                passed=False,
                check_name="coil_processing_consistency",
                message=(
                    "physics.coil_processing.output.channels='magnitude' requires "
                    "a combine (rss/sense) — a magnitude image is coil-combined."
                ),
                severity="error",
                category="coil_processing",
                yaml_keys=[
                    "physics.coil_processing.output.channels",
                    "physics.coil_processing.combine.method",
                ],
                fix_hint="Set combine.method to 'rss' (or 'sense'), or use a "
                "non-magnitude output.channels.",
            )
        if out_ch == "complex" and comb_method == "rss":
            return HealthCheckResult(
                passed=False,
                check_name="coil_processing_consistency",
                message=(
                    "physics.coil_processing.output.channels='complex' is "
                    "incompatible with combine.method='rss' (RSS produces a real "
                    "magnitude image, not complex coils)."
                ),
                severity="error",
                category="coil_processing",
                yaml_keys=[
                    "physics.coil_processing.output.channels",
                    "physics.coil_processing.combine.method",
                ],
                fix_hint="Use output.channels 'real_interleaved'/'magnitude' with "
                "rss, or combine.method 'none' with complex.",
            )

        return HealthCheckResult(
            passed=True,
            check_name="coil_processing_consistency",
            message="physics.coil_processing is consistent.",
            severity="info",
        )
