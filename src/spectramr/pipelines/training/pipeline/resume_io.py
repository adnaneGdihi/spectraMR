"""Checkpoint discovery and the resume record: the reads and writes behind `--resume`."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from spectramr.infrastructure.checkpointing.layout import CheckpointLayout
from spectramr.infrastructure.checkpointing.legacy_layout import checkpoint_layout_kwargs
from spectramr.infrastructure.checkpointing.payload import CONVERTER
from spectramr.infrastructure.checkpointing.select import pre_v1_names, select

logger = logging.getLogger(__name__)


#: Checkpoint-discovery spellings accepted by ``--resume``. Anything else must
#: be an existing file; a value that is neither raises rather than being read as
#: a path that happens not to exist yet (non-negotiable 3).
_RESUME_DISCOVERY_MODES = frozenset({"auto", "if-present"})


def _discover_resume_checkpoint(run_dir: str | Path, logging_service: Any) -> str | None:
    """The checkpoint ``auto`` / ``if-present`` resume from, or ``None``.

    Pre-1.0 files are never selected. Beside a 1.0 file they are named in the run log,
    because the module logger reaches only the dispatch ``.err`` (#2841).

    Raises:
        ConversionPendingError: A pre-1.0 conversion was interrupted (from ``select``).
        FileNotFoundError: Only pre-1.0 files are present. Starting fresh would discard
            an unconverted chain's progress, so both modes refuse (non-negotiable 3).
    """
    convert = f"python {CONVERTER} {run_dir}"
    latest = select(run_dir, "latest")  # raises ConversionPendingError mid-conversion
    legacy = pre_v1_names(run_dir)
    if not legacy:
        return str(latest) if latest else None
    directory = CheckpointLayout.for_run(run_dir).directory
    shown = ", ".join(legacy[:5]) + (f" and {len(legacy) - 5} more" if len(legacy) > 5 else "")
    if latest is None:
        raise FileNotFoundError(
            f"{directory} holds only pre-1.0 checkpoint files ({shown}), which resume does "
            f"not read. Convert the run, then resume again: {convert}"
        )
    logging_service.log_warning(
        f"[Resume] {len(legacy)} pre-1.0 checkpoint file(s) in {directory} are not "
        f"read: {shown}. Convert the run first: {convert}"
    )
    return str(latest)


def _resume_checkpoint_layout(
    resume_path: str | None, run_dir: str | Path, logging_service: Any
) -> dict[str, bool]:
    """Generator kwargs that rebuild the module layout of the checkpoint a resume loads.

    Read before the build: ZeRO restores optimizer state by flat position, so the model
    must already have the checkpoint's parameters when the optimizer is made. Step 9
    resolves the same checkpoint and owns every refusal, so an unreadable one yields
    ``{}`` here and raises there.
    """
    if not resume_path:
        return {}
    mode = str(resume_path).strip()
    try:
        path = (
            _discover_resume_checkpoint(run_dir, logging_service)
            if mode in _RESUME_DISCOVERY_MODES
            else mode
        )
        if path is None or not Path(path).is_file():
            return {}
        layout = checkpoint_layout_kwargs(path)
    except Exception:  # step 9 re-resolves and raises with the run's failure record
        logger.debug("checkpoint layout probe failed for %s", resume_path, exc_info=True)
        return {}
    if layout:
        logging_service.log_warning(
            f"[Resume] {path} was written with an older module layout; rebuilding it "
            f"({', '.join(sorted(layout))}) so the optimizer state resumes exactly."
        )
    return layout


def _stamp_resume_record(run_dir: Path, record: dict[str, Any], logger_: Any = None) -> None:
    """Record what the resume actually did, beside ``provenance.json``.

    Appends rather than overwrites: a 96 h wall-clock chain produces one entry
    per link, and the sequence of ``start_iteration`` values is what shows the
    chain advanced instead of restarting. Fail-open — a stamp must never take
    down a run that is otherwise ready to train.
    """
    try:
        target = Path(run_dir) / "resume_history.json"
        history = []
        if target.exists():
            loaded = json.loads(target.read_text())
            history = loaded if isinstance(loaded, list) else [loaded]
        record = {**record, "recorded_at": datetime.now().isoformat(timespec="seconds")}
        history.append(record)
        target.write_text(json.dumps(history, indent=2))
        if logger_ is not None:
            logger_.log_info(f"[Resume] Stamped {record['outcome']} -> {target}")
    except Exception:  # pragma: no cover - a stamp never blocks training
        logger.debug("resume record stamp failed", exc_info=True)
