"""Trajectory metric/recon."""

from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class TrajectoryHealthChecks:
    """Trajectory metric/recon."""

    def check_trajectory_metric_requires_matching_parametrization(
        self,
        config: "TrainingSettings",  # noqa: F821
    ) -> HealthCheckResult:
        """The static half of the trajectory parametrization lock (pitfall #16).

        ``k_space_trajectory_rmse`` grades a spiral ``Δk(t)``. If a config
        requests it, the chosen model MUST declare
        ``trajectory_parametrization == "spiral"`` — otherwise it is the
        diff_trajectory_opt facade (a Cartesian per-readout-line ``Δk`` graded
        against a spiral one). The runtime guard's shape check is the second lock.
        """
        check_name = "trajectory_metric_requires_matching_parametrization"
        validation = getattr(config, "validation", None)
        metrics = (validation.scoring.compute if validation else None) or []
        requested = {m.lower() for m in metrics if isinstance(m, str)}
        if not (requested & {"k_space_trajectory_rmse", "traj_rmse"}):
            return HealthCheckResult(
                True,
                check_name,
                "k_space_trajectory_rmse not requested — parametrization lock N/A.",
                "info",
            )
        model = getattr(config, "model", None)
        model_type = getattr(model, "model_type", None)
        param = None
        try:
            from spectramr.models.registry import get_model_capabilities

            caps = get_model_capabilities(model_type) if model_type else None
            param = getattr(caps, "trajectory_parametrization", None) if caps else None
        except Exception:
            param = None
        if param == "spiral":
            return HealthCheckResult(
                True,
                check_name,
                f"model {model_type!r} declares trajectory_parametrization='spiral'.",
                "info",
                category="trajectory_metric_parametrization",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"validation.metrics requests 'k_space_trajectory_rmse' (a spiral "
                f"Δk metric) but model {model_type!r} does not declare "
                f"trajectory_parametrization='spiral' (got {param!r}). Grading a "
                f"Cartesian per-line Δk as a spiral trajectory is a facade "
                f"(pitfall #16)."
            ),
            "error",
            category="trajectory_metric_parametrization",
            yaml_keys=["validation.metrics", "model.model_type"],
            fix_hint=(
                "Use a model that declares trajectory_parametrization='spiral' "
                "(e.g. spiral_trajectory_estimator), or drop k_space_trajectory_rmse."
            ),
        )

    def check_trajectory_recon_requires_measured_emit(
        self,
        config: "TrainingSettings",  # noqa: F821
    ) -> HealthCheckResult:
        """``read_measured_trajectory`` requires the dataset to emit the pair.

        If ``training.trajectory_recon.read_measured_trajectory`` is set, the
        dataset must emit ``trajectory_measured``/``trajectory_nominal`` — i.e.
        ``data.ismrmrd.emit_paired_trajectory`` must be true. Otherwise the
        supervised Δk loss has no reference (a silent no-op, pitfall #15).
        """
        check_name = "trajectory_recon_requires_measured_emit"
        training = getattr(config, "training", None)
        tr = getattr(training, "trajectory_recon", None)
        read_measured = bool(getattr(tr, "read_measured_trajectory", False))
        if not read_measured:
            return HealthCheckResult(
                True,
                check_name,
                "trajectory_recon.read_measured_trajectory not set — emit check N/A.",
                "info",
            )
        data = getattr(config, "data", None)
        ismrmrd = getattr(data, "ismrmrd", None)
        emit = bool(getattr(ismrmrd, "emit_paired_trajectory", False))
        if emit:
            return HealthCheckResult(
                True,
                check_name,
                "dataset emits paired nominal+measured trajectories.",
                "info",
                category="trajectory_recon_emit",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                "training.trajectory_recon.read_measured_trajectory=true but "
                "data.ismrmrd.emit_paired_trajectory is not set — the supervised "
                "Δk loss would have no reference (pitfall #15)."
            ),
            "error",
            category="trajectory_recon_emit",
            yaml_keys=[
                "training.trajectory_recon.read_measured_trajectory",
                "data.ismrmrd.emit_paired_trajectory",
            ],
            fix_hint="Set data.ismrmrd.emit_paired_trajectory: true (+ nominal_file_glob).",
        )
