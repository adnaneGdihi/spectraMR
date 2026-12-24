"""Acceleration present, ACS band."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating


class UndersamplingHealthChecks:
    """Acceleration present, ACS band."""

    @staticmethod
    def _strategy_expects_undersampling(config: TrainingSettings) -> bool:
        """True when the resolved strategy reconstructs from an undersampled measurement.

        The reconstruction, physics-driven and diffusion families do (and any
        strategy that declares ``applies_undersampling``); generative,
        calibration and simulator-driven strategies do not. An unresolvable
        strategy is another check's finding and counts as expecting one, so
        this check keeps its old reach there.
        """
        try:
            from spectramr.infrastructure.training.strategies.diffusion import (
                DiffusionTrainingStrategy,
            )
            from spectramr.infrastructure.training.strategies.graph_cold_diffusion_strategy import (
                GraphColdDiffusionStrategy,
            )
            from spectramr.infrastructure.training.strategies.physics_driven_strategy import (
                PhysicsDrivenTrainingStrategy,
            )
            from spectramr.infrastructure.training.strategies.reconstruction import (
                ReconstructionTrainingStrategy,
            )

            strategy_cls, error = strategy_class_tolerating(config, tolerate=(Exception,))
        except Exception:
            return True
        if error is not None:
            return True
        if not isinstance(strategy_cls, type):
            return True
        # EXACT classes for the two reconstruction bases: ReconstructionTrainingStrategy
        # is subclassed as a generic base by calibration, acquisition-learning,
        # QSM and pretraining strategies that never reconstruct from an
        # undersampled measurement (20 arms on 2026-09-02). The diffusion
        # families are matched by subclass: every cold-diffusion variant needs
        # the block.
        if strategy_cls in (ReconstructionTrainingStrategy, PhysicsDrivenTrainingStrategy):
            return True
        if issubclass(strategy_cls, (DiffusionTrainingStrategy, GraphColdDiffusionStrategy)):
            return True
        return any(
            base.__dict__.get("applies_undersampling", False) is True
            for base in strategy_cls.__mro__
        )

    @staticmethod
    def _declared_mask_producers(data: object) -> tuple[str, ...]:
        """Declared ``data.processing.transforms`` registered as producing ``mask``.

        The registry's ``produces`` declaration is the evidence, not the name, so
        a transform that stops emitting the mask stops satisfying this.
        """
        from spectramr.data.chain.registry import transforms_producing

        producers = set(transforms_producing("mask"))
        entries = getattr(getattr(data, "processing", None), "transforms", None) or []
        names = (
            getattr(e, "name", None) or (e.get("name") if isinstance(e, dict) else None)
            for e in entries
        )
        return tuple(n for n in names if n in producers)

    def check_acceleration_present(self, config: TrainingSettings) -> HealthCheckResult:
        """k-space datasets must declare an ``acceleration:`` block (no silent 1× fallback)."""  # noqa: RUF002
        data = getattr(config, "data", None)
        ds_type = str(getattr(data, "dataset_type", "") or "").lower() if data else ""
        # Match the full k-space family, not just the literal ``"kspace"`` —
        # ``m4raw`` / ``fastmri_kspace`` / ``bart_kspace`` / ``ismrmrd_kspace`` /
        # ``oracle_bssfp`` are all k-space and were silently exempted before.
        is_kspace = "kspace" in ds_type or ds_type in {
            "m4raw",
            "fastmri_knee",
            "bart_kspace",
            "ismrmrd_kspace",
            "oracle_bssfp",
        }
        if data is None or not is_kspace:
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_present",
                message="Not a k-space dataset; acceleration not required.",
                severity="info",
            )
        accel = getattr(config, "undersampling", None)
        workflow = getattr(config, "workflow", None)
        task = str(getattr(workflow, "task", "") or "").lower() if workflow else ""
        if accel is None and task.endswith("denoising"):
            # A declared denoiser (rep[0] -> NEX mean, workflow_baselines/b0) has
            # no undersampling BY DESIGN; the check used to fire on it as if the
            # block had been forgotten (cohort review 2026-09-02).
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_present",
                message="k-space dataset with workflow.task=denoising: no undersampling by design.",
                severity="info",
            )
        if accel is None and task and not task.endswith("reconstruction"):
            # A declared non-reconstruction task (synthesis, super-resolution,
            # translation, calibration, ...) on k-space data needs no block; the
            # workflow declaration is the arm's own statement of what it does.
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_present",
                message=f"k-space dataset with workflow.task={task!r}: no undersampling expected.",
                severity="info",
            )
        masking = self._declared_mask_producers(data) if accel is None else ()
        if masking:
            # The loader undersamples through a registry transform that owns the
            # acquisition `mask` (CoNEX's `complementary_rep_masking`); an
            # `undersampling:` block beside it would be a second, unread owner.
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_present",
                message=(
                    f"undersampling is applied in the loader by {list(masking)} "
                    "(data.processing.transforms), which emits the acquisition mask."
                ),
                severity="info",
            )
        if accel is None and not self._strategy_expects_undersampling(config):
            # A VAE, GAN, calibration, pretraining or simulator-driven strategy on
            # k-space data is not a reconstruction from an undersampled
            # measurement; an ``undersampling:`` block on such an arm would be
            # the inert declaration `undersampling_block_is_applied` refuses.
            # One rule for both checks (cohort review 2026-09-02).
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_present",
                message=(
                    "k-space dataset on a strategy that does not reconstruct from an "
                    "undersampled measurement: no undersampling block expected."
                ),
                severity="info",
            )
        if accel is None:
            return HealthCheckResult(
                passed=False,
                check_name="acceleration_present",
                message=(
                    "dataset_type='kspace' but no top-level undersampling: section. "
                    "The data loader will silently default to 1× (no undersampling)."  # noqa: RUF001
                ),
                severity="error",
                category="silent_fallback",
                # The block this check READS has always been the canonical
                # `config.undersampling` (above), but its remediation named the
                # pre-2026-08-02 `acceleration:` -- so a user following the fix
                # wrote a retired spelling. It loads (posture="fold"), which is
                # exactly why nothing caught it: the advice was wrong in the
                # one direction that never fails.
                #
                # `yaml_keys` is user-facing, not an auto-fix key: `cli/app.py`
                # prints it (`keys: ...`) and serialises it into the audit JSON.
                yaml_keys=["undersampling"],
                fix_hint=(
                    "Add explicit:\nundersampling:\n  base_acceleration: 4\n  center_fraction: 0.08"
                ),
            )
        return HealthCheckResult(
            passed=True,
            check_name="acceleration_present",
            message="acceleration section is present.",
            severity="info",
        )

    def check_acs_within_center_band(self, config: TrainingSettings) -> HealthCheckResult:
        """Coil-map calibration sanity for k-space power_iter/espirit arms.

        Hard invariant: ``acs_size >= kernel_size`` (a smaller ACS can't fit one
        calibration patch → degenerate maps) → error. The ACS-vs-preserved-center
        relationship (``acs_size <= center_fraction*W``) is surfaced as info:
        train/val calibrate from the dense fully-sampled target (maps are
        acceleration-invariant), so it only bites inference-time input-ACS
        calibration (the g-factor overlap).
        """
        data = getattr(config, "data", None)
        ds_type = str(getattr(data, "dataset_type", "") or "").lower() if data else ""
        is_kspace = "kspace" in ds_type or ds_type in {
            "m4raw",
            "fastmri_knee",
            "bart_kspace",
            "ismrmrd_kspace",
            "oracle_bssfp",
        }
        physics = getattr(config, "physics", None)
        coil = getattr(physics, "coil_processing", None)
        est = getattr(coil, "estimation", None)
        method = str(getattr(est, "method", "") or "").lower() if est else ""
        enabled = bool(getattr(est, "enabled", False)) if est else False
        if not is_kspace or est is None or not enabled or method not in ("power_iter", "espirit"):
            return HealthCheckResult(
                passed=True,
                check_name="acs_within_center_band",
                message="Not a k-space power_iter/espirit coil-estimation arm; n/a.",
                severity="info",
            )
        acs_size = int(getattr(est, "acs_size", 0) or 0)
        kernel_size = int(getattr(est, "kernel_size", 0) or 0)
        if acs_size < kernel_size:
            return HealthCheckResult(
                passed=False,
                check_name="acs_within_center_band",
                message=(
                    f"coil estimation acs_size={acs_size} < kernel_size="
                    f"{kernel_size}: the ACS window cannot fit one calibration "
                    "patch → degenerate coil maps."
                ),
                severity="error",
                category="config_error",
                yaml_keys=["physics.coil_processing.estimation.acs_size"],
                fix_hint="Set acs_size >= kernel_size (e.g. acs_size: 24, kernel_size: 12).",
            )
        accel = getattr(config, "undersampling", None)
        cf = getattr(accel, "center_fraction", None)
        patch = data.sampling.patch_size
        w = (
            max(int(patch[0]), int(patch[1]))
            if isinstance(patch, (list, tuple)) and len(patch) >= 2
            else None
        )
        band = int(cf * w) if (cf and w) else None
        if band is not None and acs_size > band:
            return HealthCheckResult(
                passed=True,
                check_name="acs_within_center_band",
                message=(
                    f"acs_size={acs_size} exceeds the mask center band "
                    f"~int(center_fraction*W)={band}; train/val calibrate from the "
                    "dense target (ok), but inference-time input-ACS calibration "
                    "would include aliased lines — raise center_fraction or lower "
                    "acs_size."
                ),
                severity="info",
            )
        return HealthCheckResult(
            passed=True,
            check_name="acs_within_center_band",
            message="Coil calibration ACS region supports the kernel.",
            severity="info",
        )
