"""Mask direction/acquirability."""

from spectramr.config.schemas.loader_mask_rules import loader_draws_line_mask
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class MaskHealthChecks:
    """Mask direction/acquirability."""

    def check_mask_direction_axis_declared(self, config: TrainingSettings) -> HealthCheckResult:
        """``mask_direction`` is set on a loader line mask, and phase/readout resolve at load.

        Unset on a Cartesian line mask the constructor raises (the first axis is the
        M4Raw readout), so this reports it at audit too. ``phase``/``readout`` resolve
        through ``line_axis_for``, which the accelerator also raises through.
        """
        from spectramr.infrastructure.physics.line_axis import line_axis_for

        name = "mask_direction_axis_declared"
        accel = getattr(config, "undersampling", None)
        direction = getattr(accel, "mask_direction", None)
        if direction is None:
            if not loader_draws_line_mask(config):
                return HealthCheckResult(
                    passed=True,
                    check_name=name,
                    message="undersampling.mask_direction is unset, and the loader draws no line mask.",
                    severity="info",
                )
            return HealthCheckResult(
                passed=False,
                check_name=name,
                message=(
                    f"undersampling.mask_direction is unset, but the loader draws a Cartesian line "
                    f"mask at base_acceleration={accel.base_acceleration}, which would take the first "
                    "spatial axis (the M4Raw readout). Declare mask_direction: phase with "
                    "data.acquisition, or mask_direction: y/x."
                ),
                severity="error",
                yaml_keys=["undersampling.mask_direction"],
            )
        acquisition = getattr(getattr(config, "data", None), "acquisition", None)
        axis = getattr(acquisition, "phase_encode_axis", None)
        try:
            line_axis = line_axis_for(direction, axis)
        except ValueError as exc:
            return HealthCheckResult(
                passed=False, check_name=name, message=str(exc), severity="error"
            )
        return HealthCheckResult(
            passed=True,
            check_name=name,
            message=(
                f"mask_direction={direction!r} with phase_encode_axis={axis!r} removes "
                f"lines along line_axis={line_axis!r}."
            ),
            severity="info",
        )

    def check_mask_acquirable(self, config: TrainingSettings) -> HealthCheckResult:
        """A mask on 2D Cartesian data may remove phase-encode lines only, unless acknowledged.

        ``data.acquisition.phase_encode_axis`` declares the one axis the scanner
        stepped, so a mask that is not a phase-direction line mask also removes
        readout samples, which no 2D scan can skip, and spends its budget over the
        whole grid rather than the acquired lines. The mask producer is resolved as
        ``mask_direction_is_read`` resolves it: the loader's line mask, else the
        cold-diffusion process, whose family is line-structured iff it reads a
        ``line_axis`` (``family_reads_line_axis``). ``undersampling.allow_non_acquirable_mask``
        is the acknowledgement; set where the mask is acquirable it acknowledges
        nothing and is refused as an unread knob (rule 8).
        """
        from spectramr.config.schemas.loader_mask_rules import loader_masks_lines
        from spectramr.infrastructure.physics.sampling import family_reads_line_axis
        from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
            build_process_from_config,
        )

        name = "mask_acquirable"
        accel = getattr(config, "undersampling", None)
        axis = getattr(
            getattr(getattr(config, "data", None), "acquisition", None), "phase_encode_axis", None
        )
        if accel is None or axis is None:
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message="no undersampling block or no declared phase_encode_axis.",
                severity="info",
            )
        direction = getattr(accel, "mask_direction", None)
        allowed = bool(getattr(accel, "allow_non_acquirable_mask", False))
        reason = None
        if loader_masks_lines(float(accel.base_acceleration)):
            if direction == "readout":
                reason = "the loader's line mask runs along the readout (mask_direction='readout')"
        else:
            process = build_process_from_config(config.model_dump(mode="json"), config)
            if process is not None:
                family = process.mask_type
                if not family_reads_line_axis(family):
                    reason = f"acceleration_type={family!r} is a point pattern or trajectory"
                elif direction != "phase":
                    reason = f"acceleration_type={family!r} with mask_direction={direction!r} does not remove phase-encode lines"
        keys = [
            "undersampling.acceleration_type",
            "undersampling.mask_direction",
            "undersampling.allow_non_acquirable_mask",
            "data.acquisition.phase_encode_axis",
        ]
        if reason is not None and not allowed:
            return HealthCheckResult(
                passed=False,
                check_name=name,
                message=(
                    f"{reason}, but data.acquisition.phase_encode_axis={axis} declares 2D "
                    "Cartesian data where only phase-encode lines can be skipped: the mask "
                    "undersamples the readout and its R counts the whole grid, not the "
                    "acquired lines. Use a line family with mask_direction: phase, or set "
                    "undersampling.allow_non_acquirable_mask: true for a k-space "
                    "extrapolation ablation."
                ),
                severity="error",
                yaml_keys=keys,
            )
        if reason is None and allowed:
            return HealthCheckResult(
                passed=False,
                check_name=name,
                message=(
                    "undersampling.allow_non_acquirable_mask: true, but this arm's mask "
                    "removes phase-encode lines only (or there is no mask), so the flag "
                    "acknowledges nothing. Remove it."
                ),
                severity="error",
                yaml_keys=keys,
            )
        return HealthCheckResult(
            passed=True,
            check_name=name,
            message=(
                f"{reason}; acknowledged by allow_non_acquirable_mask."
                if reason
                else "the mask removes phase-encode lines only, or there is no mask."
            ),
            severity="info",
        )

    def check_mask_direction_is_read(self, config: TrainingSettings) -> HealthCheckResult:
        """``mask_direction`` must reach a reader: a line-structured family or the loader (#1082).

        Two components read it: the cold-diffusion process, through families that
        consume a ``line_axis``, and the loader's line mask, which runs only when
        ``base_acceleration`` is not 1. A bin-wise family (``random``, ``radial``,
        ``variable_density``, ...) at base 1 reads it nowhere. The family is the one
        the arm's process resolves, built with the direction removed so the verdict
        does not depend on the phase-encode axis (``mask_direction_axis_declared``
        checks that).
        """
        from spectramr.config.schemas.loader_mask_rules import loader_masks_lines
        from spectramr.infrastructure.physics.sampling import family_reads_line_axis
        from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
            build_process_from_config,
        )

        name = "mask_direction_is_read"
        accel = getattr(config, "undersampling", None)
        direction = getattr(accel, "mask_direction", None)
        if direction is None:
            return HealthCheckResult(
                passed=True, check_name=name, message="mask_direction is unset.", severity="info"
            )
        if loader_masks_lines(float(accel.base_acceleration)):
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message=f"the loader's line mask reads mask_direction={direction!r}.",
                severity="info",
            )
        doc = config.model_dump(mode="json")
        doc["undersampling"] = {
            k: v for k, v in (doc.get("undersampling") or {}).items() if k != "mask_direction"
        }
        # The settings carry the declared-vs-defaulted record; the copy drops the direction too.
        undirected = config.model_copy(
            update={"undersampling": accel.model_copy(update={"mask_direction": None})}
        )
        process = build_process_from_config(doc, undirected)
        if process is None or family_reads_line_axis(process.mask_type):
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message=f"mask_direction={direction!r} reaches a line-structured mask.",
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name=name,
            message=(
                f"undersampling.mask_direction={direction!r} is read by nothing on this arm: "
                f"acceleration_type={process.mask_type!r} selects bins, not lines, and at "
                "base_acceleration 1 the loader applies no line mask. Remove the key "
                "(#1082)."
            ),
            severity="error",
        )

    def check_loader_line_pattern(self, config: TrainingSettings) -> HealthCheckResult:
        """The loader can draw its declared pattern, and ``equispaced`` is declared where it is read.

        The loader's line mask reads ``undersampling.sampling_pattern``, never
        ``acceleration_type``: an arm that asks for equispaced lines there trains on
        whatever ``sampling_pattern`` draws, uniform random lines when it is unset.
        """
        from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking
        from spectramr.data.rep_mask_patterns import EQUISPACED

        name = "loader_line_pattern"
        if not loader_draws_line_mask(config):
            return HealthCheckResult(
                passed=True, check_name=name, message="the loader draws no line mask.", severity="info"
            )
        accel = config.undersampling
        try:
            pattern = PhysicsInformedMasking(
                acceleration=accel.base_acceleration,
                center_fraction=accel.center_fraction,
                mask_direction="y",
                sampling_pattern=accel.sampling_pattern,
            )._pattern
        except ValueError as exc:
            return HealthCheckResult(
                passed=False,
                check_name=name,
                message=str(exc),
                severity="error",
                yaml_keys=["undersampling.sampling_pattern", "undersampling.base_acceleration"],
            )
        declared = str(accel.acceleration_type).strip().lower()
        asks_lattice = "acceleration_type" in accel.model_fields_set and declared in (
            "equispaced",
            "cartesian_equispaced",
        )
        if asks_lattice and pattern != EQUISPACED:
            return HealthCheckResult(
                passed=False,
                check_name=name,
                message=(
                    f"undersampling.acceleration_type={declared!r} is not read by the loader's line "
                    f"mask, which draws {pattern!r} lines. Set undersampling.sampling_pattern: "
                    "equispaced for evenly spaced lines, or remove acceleration_type."
                ),
                severity="warning",
                yaml_keys=["undersampling.acceleration_type", "undersampling.sampling_pattern"],
            )
        return HealthCheckResult(
            passed=True,
            check_name=name,
            message=f"the loader draws {pattern!r} lines.",
            severity="info",
        )
