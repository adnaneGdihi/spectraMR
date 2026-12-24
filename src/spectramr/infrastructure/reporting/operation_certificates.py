"""The certificates a run's calibration operations wrote into their output checkpoints' manifests."""

import logging
from pathlib import Path
from typing import Any

from spectramr.infrastructure.checkpointing.restore import read_certificates_section

logger = logging.getLogger(__name__)


def operation_certificates(experiment_dir: Path) -> dict[str, Any]:
    """``manifest.certificates`` merged over ``<run>/operations/*/checkpoints/*`` (newest file per operation wins).

    Host-side once per report; reads one checkpoint file per operation. An unreadable file is
    logged and skipped, so a bad artefact never breaks the report.
    """
    merged: dict[str, Any] = {}
    for op_dir in sorted((Path(experiment_dir) / "operations").glob("*/checkpoints")):
        files = [p for p in op_dir.iterdir() if p.is_file()]
        if not files:
            continue
        newest = max(files, key=lambda p: p.stat().st_mtime)
        try:
            merged.update(read_certificates_section(newest))
        except Exception as exc:  # a bad artefact must never break the report
            logger.warning("operation checkpoint %s unreadable: %s", newest, exc)
    return merged
