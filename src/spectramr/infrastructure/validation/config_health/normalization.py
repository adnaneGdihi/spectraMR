"""Normalization vs k-space."""

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.coil_plan import coil_mode_of
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class NormalizationHealthChecks:
    """Normalization vs k-space."""

    # ──────────────────────────────────────────────────────────────────
    # Phase: complex-data discipline
    # ──────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────
    # Phase 10 (2026-05-05): Normalization correctness audits.
    # Added after the silent-correctness audit identified the fact that
    # phase-unsafe normalization strategies (z-score, min-max) are
    # permitted by the schema with no domain-aware guard, and that the
    # mutex between ``normalize_kspace`` and image-domain normalizers
    # is enforced by a silent INFO log rather than a config-time error.
    # See docs/audits/2026-05-05-silent-correctness-audit.md §F.
    # ──────────────────────────────────────────────────────────────────

    # Image-domain normalization strategies that destroy phase when
    # applied to k-space (real-stacked or complex). Min-max rescales
    # per-tensor extrema, z-score subtracts a non-zero mean from real
    # and imag independently — both invalidate the FFT contract.
    _PHASE_UNSAFE_IMAGE_NORMS: frozenset[str] = frozenset({"standard", "minmax"})

    def check_normalization_kspace_compatibility(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Refuse an image normalizer that would run on complex k-space.

        Asks the plan the transform chain reads, legacy image flags folded, so the
        audit and the loader refuse the same arms: a k-space-serving arm (any
        ``dataset_type`` :func:`~spectramr.data.signal_domain.is_kspace_dataset_type`
        accepts, with a coil mode that keeps complex data) may only declare a pure divide.
        """
        from spectramr.data.chain.normalization_plan import NormalizationPlan

        check_name = "normalization_kspace_compatibility"
        data = getattr(config, "data", None)
        if data is None:
            return HealthCheckResult(True, check_name, "no data block", "info")
        try:
            NormalizationPlan.from_config(data)
        except ValueError as exc:
            return HealthCheckResult(
                False,
                check_name,
                str(exc),
                "error",
                category="normalization_kspace_compatibility",
                yaml_keys=[
                    "data.dataset_type",
                    "data.coils.processing_mode",
                    "data.processing.normalization_type",
                    "data.processing.normalization_kwargs",
                    "data.processing.enable_kspace_normalization",
                    "data.processing.enable_image_normalization",
                    "data.processing.enable_image_rescale",
                ],
                fix_hint=(
                    "Set data.processing.enable_kspace_normalization: true, or "
                    "normalization_type 'percentile' with normalization_kwargs "
                    "{clamp: false}, or normalization_type 'none'."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            "image normalization is phase-safe for the served domain",
            "info",
        )

    # Percentile-family normalizers are conceptually compatible with
    # k-space normalization — both compute a magnitude-percentile scale.
    # Setting both is redundant but not phase-destroying. Reserve the
    # mutex error for image-domain normalizers (minmax / z-score) which
    # would compete with the k-space normalizer if it ever ran.
    _PERCENTILE_NORMALIZERS: frozenset[str] = frozenset(
        {"percentile", "robust_percentile", "scalar"}
    )

    def check_normalize_kspace_image_norm_mutex(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Flag the silent mutex skip between image norm and k-space norm.

        The transform chain (``data/chain``) skips the image normalization
        chain with an INFO log when ``normalize_kspace=True`` and
        ``normalization_type != "none"``. Per CLAUDE.md #9 this should
        be a config-time signal, not a silent runtime skip.

        Severity tiering:
          * ``percentile``/``robust_percentile``/``scalar`` set with
            ``normalize_kspace=True``: redundant but consistent. Info.
          * ``minmax``/``standard`` with ``normalize_kspace=True``:
            ambiguous — image norm intent silently lost. Warning.
        """
        check_name = "normalize_kspace_image_norm_mutex"
        data = getattr(config, "data", None)
        if data is None:
            return HealthCheckResult(True, check_name, "no data block", "info")
        norm_type = (data.processing.normalization_type or "").lower()
        normalize_kspace = bool(data.processing.enable_kspace_normalization)
        if not normalize_kspace or norm_type in ("", "none"):
            return HealthCheckResult(True, check_name, "no mutex conflict", "info")
        if norm_type in self._PERCENTILE_NORMALIZERS:
            return HealthCheckResult(
                True,
                check_name,
                (
                    f"data.processing.enable_kspace_normalization=true and "
                    f"data.processing.normalization_type={norm_type!r} are redundant "
                    "but consistent (both percentile-based)."
                ),
                "info",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"data.processing.enable_kspace_normalization=true and "
                f"data.processing.normalization_type={norm_type!r} silently skip the "
                f"image normalizer (transform chain INFO log). "
                f"The image-norm intent is lost — keep only one."
            ),
            "warning",
            category="normalize_kspace_image_norm_mutex",
            yaml_keys=[
                "data.processing.enable_kspace_normalization",
                "data.processing.normalization_type",
            ],
            fix_hint=(
                "Either drop data.processing.normalization_type (set to 'none') "
                "or set data.processing.enable_kspace_normalization=false and pick the right "
                "image normalization."
            ),
        )

    def check_coil_flatten_image_norm_trap(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Flag the real-stacked-after-flatten + image-norm trap.

        ``coil_processing_mode='flatten'`` produces a real-stacked
        ``(2C, H, W, D)`` tensor. The ``_ComplexSafeIntensityTransform``
        wrapper only checks ``is_complex()``, which is False here —
        so a downstream z-score or min-max would silently apply per-
        channel statistics to k-space real/imag streams independently,
        destroying phase. The mutex gate in §A-2 only kicks in when
        ``normalize_kspace=True``.
        """
        check_name = "coil_flatten_image_norm_trap"
        data = getattr(config, "data", None)
        if data is None:
            return HealthCheckResult(True, check_name, "no data block", "info")
        coil_mode = (coil_mode_of(data) or "").lower()
        norm_type = (data.processing.normalization_type or "").lower()
        normalize_kspace = bool(data.processing.enable_kspace_normalization)
        if (
            coil_mode == "flatten"
            and not normalize_kspace
            and norm_type in self._PHASE_UNSAFE_IMAGE_NORMS
        ):
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"coil_processing_mode='flatten' produces a real-stacked "
                    f"(2C,H,W,D) k-space tensor, and "
                    f"normalization_type={norm_type!r} would apply per-channel "
                    f"image normalization independently to real and imag. "
                    f"Phase will be silently destroyed."
                ),
                "error",
                category="coil_flatten_image_norm_trap",
                yaml_keys=[
                    "data.coil_processing_mode",
                    "data.processing.normalization_type",
                    "data.processing.enable_kspace_normalization",
                ],
                fix_hint=(
                    "Set normalize_kspace=true with normalization_type='percentile', "
                    "or change coil_processing_mode (e.g. 'rss_image' for image-domain), "
                    "or set normalization_type='none'."
                ),
            )
        return HealthCheckResult(True, check_name, "no flatten+image-norm trap", "info")

    def check_kspace_percentile_range(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Flag percentile values outside (0, 1] — common percent/fraction confusion.

        The k-space normalizer expects a fraction in (0, 1] (e.g. 0.99
        for the 99th percentile). Users sometimes pass 99 expecting
        a percent; ``torch.quantile`` then errors at runtime, but
        catching it at config time saves an aborted training launch.
        """
        check_name = "kspace_percentile_range"
        data = getattr(config, "data", None)
        if data is None:
            return HealthCheckResult(True, check_name, "no data block", "info")
        kp = data.processing.kspace_percentile
        nk = data.processing.normalization_kwargs or {}
        candidates: list[tuple[str, float]] = []
        if kp is not None:
            candidates.append(("data.processing.kspace_percentile", float(kp)))
        if isinstance(nk, dict) and "percentile" in nk:
            try:  # noqa: SIM105
                candidates.append(
                    (
                        "data.processing.normalization_kwargs.percentile",
                        float(nk["percentile"]),
                    )
                )
            except (TypeError, ValueError):
                pass
        for key, value in candidates:
            if not (0.0 < value <= 1.0):
                return HealthCheckResult(
                    False,
                    check_name,
                    (
                        f"{key}={value} is outside (0, 1]. The k-space "
                        f"normalizer expects a quantile fraction in (0, 1] "
                        f"(e.g. 0.99 for the 99th percentile). "
                        f"Did you mean {value / 100.0:g}?"
                    ),
                    "error",
                    category="kspace_percentile_range",
                    yaml_keys=[key],
                    fix_hint=f"Set {key} to a value in (0, 1] (e.g. 0.99).",
                )
        return HealthCheckResult(
            True,
            check_name,
            "k-space percentile values are in (0, 1]",
            "info",
        )
