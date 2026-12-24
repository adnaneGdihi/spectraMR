"""Small writers and formatters the pipeline's last phases share."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from spectramr.core.wall_clock import resolve_yield_marker_path
from spectramr.infrastructure.services.tensorboard_writer import TensorBoardWriter
from spectramr.infrastructure.training.mixed_precision import resolve_amp_precision
from spectramr.infrastructure.training.strategy_factory import paradigm_of

logger = logging.getLogger(__name__)


def _write_yield_marker(run_dir: Path, result: dict[str, Any], logger_: Any = None) -> None:
    """Tell the launcher this run stopped early and wants requeueing.

    A file rather than an exit code, because a process-group arm yields inside a
    ``torch.distributed.run`` worker whose status the launcher collapses. WHERE
    the file goes is the launcher's decision, not ours — see
    :func:`~spectramr.core.wall_clock.resolve_yield_marker_path`.
    """
    try:
        target = resolve_yield_marker_path(run_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "resume_from_iteration": result.get("resume_from_iteration"),
                    "iterations_completed": result.get("iterations_completed"),
                    "yielded_at": datetime.now().isoformat(timespec="seconds"),
                },
                indent=2,
            )
        )
        if logger_ is not None:
            logger_.log_info(f"[WallClock] Wrote yield marker: {target}")
    except Exception:  # pragma: no cover - a marker never blocks teardown
        logger.debug("yield marker write failed", exc_info=True)


#: CUDA faults the driver reports on a LATER synchronisation than the launch that
#: caused them. The traceback then names whichever op happened to sync, so the
#: frame is evidence of nothing. ``device-side assert`` is included because its
#: own message already says to set the variable; the rest never say so.
_ASYNC_CUDA_FAULTS = (
    "misaligned address",
    "an illegal memory access",
    "unspecified launch failure",
    "device-side assert triggered",
)


def _async_cuda_fault_hint(exc: BaseException) -> str | None:
    """Say that the traceback of an async CUDA fault points at the wrong frame.

    Three ``kspace_cold_diffusion`` arms died with ``CUDA error: misaligned
    address`` on the 2026-09-17 dispatch, all three blaming the same
    ``ChannelAttention`` line -- which is simply where the next synchronisation
    landed. Re-running unchanged reproduces the same useless frame, so the
    operator needs the serialising flag named at the point of failure rather
    than in a doc they have no reason to open.
    """
    text = str(exc)
    if "CUDA error:" not in text and "AcceleratorError" not in type(exc).__name__:
        return None
    if not any(fault in text for fault in _ASYNC_CUDA_FAULTS):
        return None
    return (
        "[async CUDA fault] The traceback above names the operation that "
        "SYNCHRONISED, not the kernel that faulted -- CUDA reports these "
        "asynchronously, so the frame is not the culprit and re-running "
        "unchanged reproduces the same misdirection. Re-run this arm with "
        "CUDA_LAUNCH_BLOCKING=1 to serialise launches and get a traceback that "
        "names the real kernel. If it then lands somewhere else each time, "
        "suspect the node: `cudnn.benchmark` re-autotunes per process, so the "
        "algorithm selection -- and any alignment requirement it carries -- "
        "varies run to run on identical config."
    )


def _format_duration(seconds: float) -> str:
    """Render a wall-clock duration as ``HH:MM:SS`` (or ``Dd HH:MM:SS``)."""
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _write_hparams(tb_writer: TensorBoardWriter, config: Any) -> None:
    """Write this run's HParams entry, paired with its final metrics.

    This is the feature that pays for the rest of the TensorBoard surface.
    Pitfall #17 (confounded ablation) is the second-largest failure class in
    this repo's own validation sweep -- 195 findings -- and the HParams view is
    what makes "this variant differs from its control in more than the one knob
    it claims to test" visible across runs instead of per-chart.

    The selection is deliberately the axes an ablation actually varies. Reading
    them off the resolved config rather than `metadata` means what is recorded
    is what the run USED, not what the arm claimed.

    Soft-fails with a warning, like ``_emit_run_summary`` above. Both call
    sites sit in ``run_training_pipeline``'s wrap-up -- one after a successful
    loop, one inside the ``except`` handler -- so a raise here either discards
    a finished run's result or replaces the real training error with this one.
    That is what the ``precision.use_amp`` typo did on 2026-08-12: the success-
    path call raised, the handler logged "Critical Training Error", and then the
    handler's own call raised the same AttributeError uncaught.
    """
    try:
        opt = config.optimization
        # ``precision`` is (enabled, dtype) and ``dtype='float32'`` disables AMP
        # even when ``enabled`` is true -- three states, not two. Ask the
        # resolver BaseTrainingStrategy itself uses, so the recorded axis is
        # what autocast did.
        amp_enabled, _ = resolve_amp_precision(opt.precision.enabled, opt.precision.dtype)
        hparams: dict[str, Any] = {
            "model_type": config.model.model_type,
            "training_mode": config.training.training_mode,
            "paradigm": paradigm_of(config),
            "learning_rate": opt.optimizer.learning_rate,
            "optimizer": opt.optimizer.type,
            "batch_size": config.data.loader.batch_size,
            "amp": amp_enabled,
            "grad_accum": opt.gradient.accumulation_steps,
        }
        # ``metadata`` is the typed ``ExperimentMetadataSchema``; a bare attribute
        # read, so a renamed field fails loud instead of returning None to the dashboard.
        metadata = config.metadata
        baseline = metadata.baseline if metadata is not None else None
        if baseline:
            # `metadata.baseline` names the sibling this arm is a variant OF, so
            # the dashboard can sort a control next to the arms that cite it.
            hparams["baseline"] = baseline
        tb_writer.hparams(hparams)
    except Exception as exc:
        logger.warning("HParams stamp failed (%s)", exc)
