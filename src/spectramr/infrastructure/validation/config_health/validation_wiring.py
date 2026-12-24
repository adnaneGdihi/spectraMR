"""Validation path, val batch, split redundancy."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import model_registry


class ValidationWiringHealthChecks:
    """Validation path, val batch, split redundancy."""

    @staticmethod
    def _validation_sample_is_a_stub(cls: type) -> bool:
        """True when ``cls.validation_sample`` can only raise ``NotImplementedError``.

        A method that raises on *some* path and returns on another is a live
        implementation with a guard; one that carries a ``raise NotImplementedError``
        and no ``return``/``yield`` anywhere cannot produce a reconstruction on any
        input. Verified to separate the four adapters on ``dev``: the base and
        ``FDBBaseline`` are stubs, ``CDiffMRBaseline`` and ``Shen2024Baseline`` are not.
        """
        import ast
        import inspect
        import textwrap

        fn = None
        for klass in getattr(cls, "__mro__", (cls,)):
            if "validation_sample" in vars(klass):
                fn = vars(klass)["validation_sample"]
                break
        if fn is None:
            return False
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        except (OSError, TypeError, SyntaxError, IndentationError):
            # No source (C extension, exec'd class): unprovable, so not asserted.
            return False

        nodes = list(ast.walk(tree))
        returns_a_value = any(
            isinstance(n, ast.Return) and n.value is not None for n in nodes
        ) or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in nodes)
        raises_not_implemented = any(
            isinstance(n, ast.Raise)
            and n.exc is not None
            and (
                (
                    isinstance(n.exc, ast.Call)
                    and getattr(n.exc.func, "id", "") == "NotImplementedError"
                )
                or getattr(n.exc, "id", "") == "NotImplementedError"
            )
            for n in nodes
        )
        return raises_not_implemented and not returns_a_value

    def check_validation_path_is_wired(self, config: TrainingSettings) -> HealthCheckResult:
        """Tier-1: an arm whose validation drives a reverse process must have one.

        ``UpstreamProcessStrategy`` validates through the adapter's own
        ``validation_sample`` rather than a bare ``forward``. When that method is a
        stub, every validation batch raises, ``_run_validation`` correctly refuses to
        call the run passing — and all of it happens at the FIRST eval interval, after
        the training budget up to that point has already been spent.

        ``baseline_fdb`` cost 999 iterations and 18 minutes of GPU that way on
        2026-09-21 while ``audit --strict`` reported it clean (#2255). Its three
        sibling baselines declare ``metadata.status='needs_implementation'`` and are
        refused in under two seconds; this check gives the same answer to an arm whose
        gap is in the code rather than in its metadata.

        Declaring the status is the accepted way to run one anyway: the launch guard
        then names it, and ``--allow-status needs_implementation`` is an explicit
        wiring exercise rather than an accident.
        """
        model_type = getattr(getattr(config, "model", None), "model_type", "") or ""
        if not model_type:
            return HealthCheckResult(
                passed=True,
                check_name="validation_path_is_wired",
                message="no model_type to resolve",
                severity="info",
            )

        from spectramr.config.schemas.base import LAUNCH_REFUSED_STATUSES

        status = getattr(getattr(config, "metadata", None), "status", None)
        if status in LAUNCH_REFUSED_STATUSES:
            return HealthCheckResult(
                passed=True,
                check_name="validation_path_is_wired",
                message=f"metadata.status={status!r} already refuses this arm at launch",
                severity="info",
            )

        try:
            MODEL_REGISTRY = model_registry(populate="if_empty")  # noqa: N806
        except Exception as e:
            return HealthCheckResult(
                passed=False,
                check_name="validation_path_is_wired",
                message=(
                    f"model registry unavailable ({e}); the validation-path check "
                    "could NOT run — an import regression, not a clean config"
                ),
                severity="error",
            )

        entry = MODEL_REGISTRY.get(model_type)
        cls = entry.get("class") if entry else None
        if cls is None or not self._validation_sample_is_a_stub(cls):
            return HealthCheckResult(
                passed=True,
                check_name="validation_path_is_wired",
                message=f"model_type='{model_type}' has no stubbed validation_sample",
                severity="info",
            )

        return HealthCheckResult(
            passed=False,
            check_name="validation_path_is_wired",
            message=(
                f"model_type='{model_type}' ({cls.__qualname__}.validation_sample) can "
                "only raise NotImplementedError, so EVERY validation batch will fail and "
                "the run will abort at the first eval interval — after spending the "
                "training budget up to that point"
            ),
            severity="error",
            yaml_keys=["model.model_type", "metadata.status"],
            category="validation_path_is_wired",
            fix_hint=(
                "Implement validation_sample, or declare "
                "metadata.status='needs_implementation' with a status_reason so the arm "
                "is refused at launch like its siblings (run it deliberately with "
                "--allow-status needs_implementation)."
            ),
        )

    def check_val_batch_size(self, config: TrainingSettings) -> HealthCheckResult:
        """Warn if ``validation.val_batch_size`` is missing on a >50M-param model."""
        validation = getattr(config, "validation", None)
        model = getattr(config, "model", None)
        if validation is None or model is None:
            return HealthCheckResult(
                passed=True,
                check_name="val_batch_size",
                message="No validation or model section.",
                severity="info",
            )
        if (validation.loader.batch_size if validation else None) is not None:
            return HealthCheckResult(
                passed=True,
                check_name="val_batch_size",
                message="val_batch_size explicitly set.",
                severity="info",
            )
        # Heuristic: if the model has 'features' or large channel_mult, warn.
        kwargs = getattr(model, "model_kwargs", None) or {}
        features = kwargs.get("features", []) if isinstance(kwargs, dict) else []
        feature_sum = sum(int(f) for f in features) if isinstance(features, (list, tuple)) else 0
        if feature_sum > 1024:
            return HealthCheckResult(
                passed=False,
                check_name="val_batch_size",
                message=(
                    "Large model (sum of feature channels > 1024) without explicit "
                    "validation.val_batch_size — validation may OOM on the same GPU."
                ),
                severity="warning",
                category="oom_risk",
                yaml_keys=["validation.val_batch_size"],
                fix_hint="Add: validation.val_batch_size: 1 or 2.",
            )
        return HealthCheckResult(
            passed=True,
            check_name="val_batch_size",
            message="Model is small; val_batch_size default OK.",
            severity="info",
        )

    def check_validation_split_redundancy(self, config: TrainingSettings) -> HealthCheckResult:
        """Flag ``validation.split`` when an authoritative source is also set.

        Anchor: experiment_11_kspace_cold_diffusion mosaic triage 2026-05-28.

        The validation set composition has three competing knobs:
          * ``data.split_strategy: manifest`` + ``data.validation_index_path``
            (manifest is authoritative)
          * ``data.validation_split`` (random fraction — read by
            ``data/builders/dataset_instantiator.py`` and ``data/index/manifest_loader.py``)
          * ``validation.split`` (read by NOTHING in src/spectramr — a dead
            knob; CLAUDE.md pitfall #15)

        Flagging the conflict at audit time prevents the YAML author
        from believing they've set the val fraction when the runtime
        actually loaded a manifest.
        """
        data = getattr(config, "data", None)
        val = getattr(config, "validation", None)
        if data is None or val is None:
            return HealthCheckResult(
                passed=True,
                check_name="validation_split_redundancy",
                message="data or validation section absent.",
                severity="info",
            )
        val_split_set = "split" in getattr(val, "model_fields_set", set())
        split_strategy = data.split.type
        validation_index_path = data.source.validation_index_path
        if not val_split_set:
            return HealthCheckResult(
                passed=True,
                check_name="validation_split_redundancy",
                message="validation.split not user-declared.",
                severity="info",
            )
        problems = []
        if validation_index_path is not None:
            problems.append(
                f"validation_index_path={validation_index_path!r} is "
                "authoritative — validation.split is silently ignored."
            )
        if (
            split_strategy is not None
            and str(getattr(split_strategy, "value", split_strategy)).lower() == "manifest"
        ):
            problems.append(
                "data.split.type='manifest' loads the val set from the "
                "manifest — validation.split is silently ignored."
            )
        # Dead-knob warning even when nothing else is set (validation.split
        # is read by no code in src/spectramr as of 2026-05-28).
        problems.append(
            "validation.split has no reader in src/spectramr (CLAUDE.md #15: "
            "exposed knob with no consumer). Use "
            "data.split.validation_fraction for the random-split case."
        )
        return HealthCheckResult(
            passed=False,
            check_name="validation_split_redundancy",
            message=" / ".join(problems),
            severity="warning",
            category="config_consistency",
            yaml_keys=[
                "validation.split",
                "data.split.type",
                "data.validation_index_path",
                "data.split.validation_fraction",
            ],
            fix_hint=(
                "Remove validation.split. For a manifest-driven split "
                "(experiment_11), keep data.validation_index_path. For "
                "a random split, set data.split.validation_fraction instead."
            ),
        )
