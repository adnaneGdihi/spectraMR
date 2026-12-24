"""Checkpoint existence, staging routes."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class CheckpointHealthChecks:
    """Checkpoint existence, staging routes."""

    @staticmethod
    def _resolve_checkpoint_paths(config: TrainingSettings) -> list[tuple[str, str]]:
        """Collect (yaml_key, path) for every declared checkpoint / basis / template."""
        out: list[tuple[str, str]] = []
        candidates = (
            (
                "training.distillation.teacher_checkpoint",
                ("training", "distillation", "teacher_checkpoint"),
            ),
            ("model.checkpoint_path", ("model", "checkpoint_path")),
            (
                "training.privileged.teacher_checkpoint",
                ("training", "privileged", "teacher_checkpoint"),
            ),
            (
                "certification.conformal.marker_basis_path",
                ("certification", "conformal", "marker_basis_path"),
            ),
            (
                "training.twin_dps.marker_template_path",
                ("training", "twin_dps", "marker_template_path"),
            ),
        )
        for key, chain in candidates:
            obj: object | None = config
            for attr in chain:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if isinstance(obj, str) and obj:
                out.append((key, obj))
            elif isinstance(obj, (list, tuple)):
                out.extend((key, p) for p in obj if isinstance(p, str) and p)
        return out

    def check_checkpoint_existence(self, config: TrainingSettings) -> HealthCheckResult:
        """Tier-1 (VF plan CW-2): declared checkpoint / basis / template paths exist.

        Warning severity so a plain ``spectramr audit`` does not hard-fail on a
        cluster path that is legitimately absent locally; ``--strict`` (the
        smoke / dispatch wrapper) escalates it to a hard gate — the intended
        pre-flight that stops an arm whose upstream artefact was never built.
        """
        name = "checkpoint_existence"
        from pathlib import Path

        declared = self._resolve_checkpoint_paths(config)
        if not declared:
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message="No checkpoint / basis dependency declared.",
                severity="info",
            )
        missing = [(k, p) for k, p in declared if not Path(p).exists()]
        if not missing:
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message=f"All {len(declared)} declared checkpoint/basis path(s) present.",
                severity="info",
            )

        # Campaign-dependency deferral (VF Option A, 2026-06-16). A downstream
        # eval/calibration/DPS arm may declare ``checkpoint.produced_by_arm`` —
        # the upstream campaign arm that builds its checkpoint(s). When set, a
        # still-absent *campaign-artefact-rooted* checkpoint is a deferred
        # dependency (the campaign runner builds the producer first), so the
        # standalone --strict pre-flight info-passes instead of hard-failing.
        # The deferral is deliberately narrow (CLAUDE.md #15 — validate, don't
        # rubber-stamp): it does NOT cover non-artefact paths (a typo'd local
        # path) or precomputed data artefacts (marker basis/template tensors,
        # which no training arm produces). The real existence gate still fires
        # at actual checkpoint-load time.
        produced_by = getattr(getattr(config, "checkpoint", None), "produced_by_arm", None)
        produced_by = produced_by.strip() if isinstance(produced_by, str) else None
        if produced_by:
            artefact_roots = ("experiments/active/", "experiments/results/")

            def _is_checkpoint_key(key: str) -> bool:
                return "checkpoint" in key

            def _is_artefact_rooted(path: str) -> bool:
                norm = path.replace("\\", "/").lstrip("./")
                return any(r in norm for r in artefact_roots)

            deferred = [
                (k, p) for k, p in missing if _is_checkpoint_key(k) and _is_artefact_rooted(p)
            ]
            remaining = [m for m in missing if m not in deferred]
            invalid_defer = [(k, p) for k, p in remaining if _is_checkpoint_key(k)]
            data_missing = [(k, p) for k, p in remaining if not _is_checkpoint_key(k)]

            if invalid_defer:
                return HealthCheckResult(
                    passed=False,
                    check_name=name,
                    message=(
                        f"checkpoint.produced_by_arm='{produced_by}' only defers "
                        "campaign-artefact checkpoints rooted under experiments/active/ "
                        "or experiments/results/; these declared path(s) are not: "
                        + ", ".join(f"{k}={p}" for k, p in invalid_defer)
                    ),
                    severity="error",
                    yaml_keys=[k for k, _ in invalid_defer],
                    fix_hint="Point the checkpoint at the producer arm's campaign-artefact "
                    "output path, or drop produced_by_arm and provide the file.",
                )
            if data_missing:
                return HealthCheckResult(
                    passed=False,
                    check_name=name,
                    message=(
                        "Missing precomputed data artefact(s) (NOT produced by a training "
                        f"arm, so not covered by produced_by_arm='{produced_by}'): "
                        + ", ".join(f"{k}={p}" for k, p in data_missing)
                    ),
                    severity="warning",
                    yaml_keys=[k for k, _ in data_missing],
                    fix_hint="Generate the precomputed artefact (e.g. marker basis/template "
                    "tensor) and commit it; produced_by_arm does not build data artefacts.",
                )
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message=(
                    f"{len(deferred)} checkpoint(s) deferred to upstream campaign "
                    f"producer '{produced_by}' (built at campaign dispatch, gated at "
                    "checkpoint-load): " + ", ".join(f"{k}={p}" for k, p in deferred)
                ),
                severity="info",
                yaml_keys=[k for k, _ in deferred],
            )

        return HealthCheckResult(
            passed=False,
            check_name=name,
            message="Missing declared artefact(s): " + ", ".join(f"{k}={p}" for k, p in missing),
            severity="warning",
            yaml_keys=[k for k, _ in missing],
            fix_hint="Produce the upstream artefact first (campaign dependency "
            "graph), declare checkpoint.produced_by_arm if an upstream campaign arm "
            "builds it, or remove the declaration; --strict gates dispatch on this.",
        )

    def check_staging_routes_wired(self, config: TrainingSettings) -> HealthCheckResult:
        """Refuse ``data.staging.mode: node_local`` on a route that cannot stage its files.

        Same resolver and table as ``DatasetInstantiator``, so the audit and the build cannot
        disagree about which routes are staged.
        """
        from spectramr.data.staging.routes import staging_refusal

        refusal = staging_refusal(config.data)
        if refusal is None:
            return HealthCheckResult(
                True,
                "staging_routes_wired",
                "data.staging is off, or its route stages every file it reads.",
                "info",
            )
        return HealthCheckResult(False, "staging_routes_wired", refusal, "error")
