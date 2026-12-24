"""Reveal attribution preconditions."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class AttributionHealthChecks:
    """Reveal attribution preconditions."""

    def check_reveal_attribution_preconditions(self, config: TrainingSettings) -> HealthCheckResult:
        """``reveal_attribution`` needs a reverse mode, a mask family and a domain.

        The schema validator can only see inside ``validation.sampling``, so it
        catches the sampler requirement and nothing else. The other three live in
        ``model`` and ``undersampling`` — different top-level blocks — and this
        layer is the one that may read all of them at once.

        Without this the arm audits clean, trains, and raises at its FIRST
        validation. That is not a quiet gap either: every failure mode here is
        architecture-determined rather than data-dependent, so every batch
        raises, ``val_count`` reaches 0, and the F36 guard turns it into a
        run-level error hours in (pitfall 9 — reject at load instead).
        """
        name = "reveal_attribution_preconditions"
        sampling = getattr(getattr(config, "validation", None), "sampling", None)
        if not bool(getattr(sampling, "reveal_attribution", False)):
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message="validation.sampling.reveal_attribution is off.",
                severity="info",
            )

        from spectramr.models.diffusion.reveal_attribution import PARTITIONED_REVERSE_MODES
        from spectramr.models.diffusion.reveal_lines import (
            DIRECTION_DEPENDENT_ACCELERATION_TYPES,
            NON_LINE_ACCELERATION_TYPES,
        )

        problems: list[str] = []

        # 1. The reverse mode must write each coefficient once and freeze it.
        kwargs = getattr(getattr(config, "model", None), "model_kwargs", None) or {}
        mode = str(kwargs.get("reverse_sampling_mode", "additive"))
        if mode not in PARTITIONED_REVERSE_MODES:
            problems.append(
                f"model.model_kwargs.reverse_sampling_mode={mode!r} rewrites "
                "coefficients across steps, so no step 'wrote' a given bin "
                f"(need one of {sorted(PARTITIONED_REVERSE_MODES)}). Note "
                "'additive' is the constructor default, so an arm that omits the "
                "key gets it."
            )

        # 2. The mask must be a band of lines. `resolve_line_axis` is the
        #    authority and decides from the plane, but it cannot run until
        #    validation; the family name is what is knowable now.
        accel = getattr(config, "undersampling", None)
        accel_type = str(getattr(accel, "acceleration_type", "") or "").lower()
        direction = getattr(accel, "mask_direction", None)
        if accel_type in NON_LINE_ACCELERATION_TYPES:
            problems.append(
                f"undersampling.acceleration_type={accel_type!r} is a point "
                "pattern or non-Cartesian trajectory; it partitions by reveal "
                "step but has no band of lines to attribute error to."
            )
        elif accel_type in DIRECTION_DEPENDENT_ACCELERATION_TYPES and not direction:
            problems.append(
                f"undersampling.acceleration_type={accel_type!r} is line-structured "
                "only when undersampling.mask_direction names the axis; it is unset."
            )

        # 3. The band selector is a k-space mask, so the prediction must be
        #    k-space. Same resolver the visualization path uses.
        try:
            from spectramr.infrastructure.training.utils.domain_inference import (
                needs_ifft_for_visualization,
            )

            predicts_kspace, _ = needs_ifft_for_visualization(config)
        except Exception:  # pragma: no cover - resolver failure is its own check
            predicts_kspace = True
        if not predicts_kspace:
            problems.append(
                "the model predicts in image space; a k-space band mask cannot "
                "select its coefficients."
            )

        if problems:
            joined = "\n  - ".join(problems)
            return HealthCheckResult(
                passed=False,
                check_name=name,
                message=(
                    "validation.sampling.reveal_attribution: true, but this arm "
                    f"cannot produce a reveal partition:\n  - {joined}\n"
                    "Set reveal_attribution: false, or change the declaration(s) "
                    "above. Left as-is the run trains and then fails at its first "
                    "validation."
                ),
                severity="error",
            )
        return HealthCheckResult(
            passed=True,
            check_name=name,
            message=(
                f"reveal_attribution: true with reverse_sampling_mode={mode!r}, "
                f"acceleration_type={accel_type or '<unset>'!r}, k-space prediction."
            ),
            severity="info",
        )
