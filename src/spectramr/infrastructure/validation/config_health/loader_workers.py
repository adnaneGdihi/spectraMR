"""Persistent workers on a short paired-NIfTI epoch."""

import math

from spectramr.config.schemas.data.constants import PAIRED_NIFTI_DATASET_TYPES
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult

# The paired-NIfTI set plus mrixfields (the paired set owner lives in config constants).
_PAIRED_NIFTI_PLUS_MRIXFIELDS = PAIRED_NIFTI_DATASET_TYPES | frozenset({"mrixfields"})


# Under this many iterations per epoch, per-epoch worker respawn stops amortizing.
_SHORT_EPOCH_ITERS = 50


class LoaderWorkerHealthChecks:
    """Persistent workers."""

    @staticmethod
    def _resolve_manifest_path(path: str) -> str:
        try:
            from spectramr.data.index.path_resolver import PathResolver

            # must_exist=False: the audit reports an absent manifest as skipped, not as an error.
            return str(PathResolver.resolve(path, must_exist=False))
        except Exception:
            return path

    def check_persistent_workers_on_short_epoch(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """Reject ``num_workers>0`` + ``persistent_workers=False`` on a tiny manifest.

        Anchor: 2026-07-10 mrixfields cluster burn. A DataLoader with
        ``persistent_workers=False`` tears down and re-forks its workers at every
        epoch boundary, and each fresh worker re-imports torch + the model registry
        (the ~30-60 s cost the CLI banner warns about). That amortizes fine over a
        long epoch and is ruinous over a short one: 45 volumes at ``batch_size: 4``
        is a 12-iteration epoch, so 4 workers respawned every 12 steps held the GPU
        at ~0% util across ~70 arms for days. It never crashed — the run just
        crawled at ~3.5 s/it, so no crash/dead-loss detector saw it.

        Scoped to dataset types where ONE manifest record yields ONE training sample, so
        ``len(records) / batch_size`` is a sound epoch-length bound. Slice-expanding
        types are skipped rather than guessed at (a wrong estimate here would be a
        false positive that blocks a legitimate config).
        """
        data = getattr(config, "data", None)
        dataset_type = str(getattr(data, "dataset_type", "") or "") if data else ""
        if dataset_type not in _PAIRED_NIFTI_PLUS_MRIXFIELDS:
            return HealthCheckResult(
                passed=True,
                check_name="persistent_workers_on_short_epoch",
                message=(
                    f"dataset_type={dataset_type!r} is not 1-sample-per-record; "
                    f"epoch length is not statically bounded here. n/a."
                ),
                severity="info",
            )

        num_workers = int(getattr(getattr(data, "loader", None), "num_workers", 0) or 0)
        persistent = bool(getattr(getattr(data, "loader", None), "persistent_workers", False))
        if num_workers == 0 or persistent:
            return HealthCheckResult(
                passed=True,
                check_name="persistent_workers_on_short_epoch",
                message=(
                    f"num_workers={num_workers}, persistent_workers={persistent}: "
                    f"no per-epoch worker respawn."
                ),
                severity="info",
            )

        from spectramr.data.splits.split_leakage_core import read_declared

        records = None
        for attr in ("index_path", "paired_manifest_path", "manifest_path"):
            path = getattr(data, attr, None)
            if not path:
                continue
            records, _ = read_declared(self._resolve_manifest_path(str(path)), attr)
            if records is not None:
                break

        if records is None:
            return HealthCheckResult(
                passed=True,
                check_name="persistent_workers_on_short_epoch",
                message="Train manifest absent (gitignored?); cannot bound epoch length. Skipped.",
                severity="info",
            )

        batch_size = max(1, int(getattr(getattr(data, "loader", None), "batch_size", 1) or 1))
        iters_per_epoch = math.ceil(len(records) / batch_size)
        if iters_per_epoch >= _SHORT_EPOCH_ITERS:
            return HealthCheckResult(
                passed=True,
                check_name="persistent_workers_on_short_epoch",
                message=(f"~{iters_per_epoch} iterations/epoch: worker respawn amortizes."),
                severity="info",
            )

        return HealthCheckResult(
            passed=False,
            check_name="persistent_workers_on_short_epoch",
            message=(
                f"{len(records)} records at batch_size={batch_size} is a "
                f"~{iters_per_epoch}-iteration epoch, but num_workers={num_workers} "
                f"with persistent_workers=False re-forks (and re-imports torch in) "
                f"every worker every {iters_per_epoch} steps. This starves the GPU to "
                f"~0% util without ever crashing."
            ),
            severity="warning",
            category="data_misconfiguration",
            yaml_keys=[
                "data.persistent_workers",
                "data.num_workers",
                "data.batch_size",
            ],
            fix_hint="Set data.persistent_workers: true (keeps workers, and their caches, alive across epochs).",
        )
