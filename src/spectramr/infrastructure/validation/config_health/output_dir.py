"""Output_dir convention."""

from spectramr.config.settings import TrainingSettings  # noqa: I001
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.identity_paths import results_relative


class OutputDirHealthChecks:
    """Output_dir convention."""

    # ─────────────────────────────────────────────────────────────── #
    # F-OUT / 2026-05-17 round 6 — training.output_dir convention
    #
    # The canonical results directory is
    # ``experiments/results/<experiment_name>``. 197 YAMLs in the
    # 2026-05-16 smoke run either omitted ``training.output_dir``
    # entirely (77), used the deprecated ``linear_configs/`` legacy
    # subdirectory (85), or pointed at the wrong prefix (35:
    # ``experiments/active/<name>`` self-referential,
    # ``experiments/outputs/``, ``experiments/test_experiments/``,
    # etc.). The runtime effect: validation PNGs, mosaics, and
    # checkpoints land in arbitrary locations, breaking
    # ``mosaic_validation.py`` discovery and the
    # ``no_validation_images_report``.
    #
    # Audit anchor: TODO/audit/smoke_audit_20260516.md §F-OUT.
    # ─────────────────────────────────────────────────────────────── #

    _OUTPUT_DIR_DEPRECATED_PREFIXES: frozenset[str] = frozenset(
        {
            "experiments/results/linear_configs/",
            "experiments/active/",
            "experiments/outputs/",
            "experiments/test_experiments/",
        }
    )

    def check_output_dir_convention(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """``training.output_dir`` must be ``experiments/results/<name>``.

        Severities:

        - ``info`` (passes): output_dir starts with
          ``experiments/results/`` and isn't under
          ``linear_configs/``.
        - ``warning`` (passed=False, severity="warning"):
          output_dir absent → defaults to a generic location;
          mosaic discovery breaks.
        - ``error`` (passed=False, severity="error"): output_dir
          under one of the deprecated prefixes.
        """
        check_name = "output_dir_convention"
        training = getattr(config, "training", None)
        if training is None:
            return HealthCheckResult(
                True,
                check_name,
                "no training block",
                "info",
            )
        output_dir = getattr(training, "output_dir", None)
        if not output_dir:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "training.output_dir is absent — validation PNGs, "
                    "mosaics, and checkpoints land in the runtime "
                    "default which breaks mosaic_validation.py "
                    "discovery and the no_validation_images_report. "
                    "Set training.output_dir: "
                    "experiments/results/<experiment_name>."
                ),
                "warning",
                category="output_dir_missing",
                yaml_keys=["training.output_dir"],
                fix_hint=(
                    "Add `training.output_dir: "
                    "experiments/results/<your_experiment_name>` to "
                    "the YAML. The smoke wrapper + mosaic tooling "
                    "auto-discover under this prefix."
                ),
            )
        path = results_relative(str(output_dir))
        for bad in self._OUTPUT_DIR_DEPRECATED_PREFIXES:
            if path.startswith(bad):
                return HealthCheckResult(
                    False,
                    check_name,
                    (
                        f"training.output_dir='{path}' uses the "
                        f"deprecated prefix '{bad}'. The canonical "
                        f"location is 'experiments/results/"
                        f"<experiment_name>'. Outputs under the "
                        f"deprecated prefix are not picked up by "
                        f"mosaic_validation.py or process_smoke_log.py."
                    ),
                    "error",
                    category="output_dir_deprecated",
                    yaml_keys=["training.output_dir"],
                    fix_hint=(
                        "Rewrite training.output_dir to "
                        "'experiments/results/<experiment_name>' "
                        "(use the YAML stem as the name)."
                    ),
                )
        if not path.startswith("experiments/results/"):
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"training.output_dir='{path}' does not start "
                    f"with 'experiments/results/'. The smoke tooling "
                    f"expects this convention; non-standard paths "
                    f"break mosaic_validation.py auto-discovery."
                ),
                "warning",
                category="output_dir_nonstandard",
                yaml_keys=["training.output_dir"],
                fix_hint=(
                    "Use 'experiments/results/<experiment_name>' as "
                    "the prefix. If you genuinely need a different "
                    "location, add a `tests/` regression and document "
                    "the exception."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            (f"training.output_dir='{path}' follows the experiments/results/<name> convention."),
            "info",
        )

    def check_epochs_max_iterations_mutex(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Info: both ``epochs`` and ``max_iterations`` are set.

        The training loop uses ``max_iterations`` as the canonical
        cap; ``epochs`` is informational/decorative. Setting both is
        the codebase convention, but this check exists to surface the
        ambiguity in JSON audit reports for tooling. Severity is
        ``info`` so it doesn't count as a warning.
        """
        check_name = "epochs_max_iterations_mutex"
        training = getattr(config, "training", None)
        if training is None:
            return HealthCheckResult(True, check_name, "no training block", "info")
        epochs = getattr(training, "epochs", None)
        max_it = getattr(training, "max_iterations", None)
        epochs_set = epochs is not None and int(epochs) > 1
        max_it_set = max_it is not None and int(max_it) > 0
        if epochs_set and max_it_set:
            return HealthCheckResult(
                True,  # informational only — codebase convention sets both
                check_name,
                (
                    f"training.epochs={epochs} and training.max_iterations="
                    f"{max_it} both set; max_iterations wins (loop cap)."
                ),
                "info",
            )
        return HealthCheckResult(True, check_name, "no mutex conflict", "info")
