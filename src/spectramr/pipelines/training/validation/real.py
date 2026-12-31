"""The second validation pass of ``data.mixed.validate_real``: held-out measured records.

Its metrics stay apart from the simulated ones: ``val_real_*`` in the log and tracker, and a
``val_real/`` directory beside the run's CSV files. Nothing here feeds checkpoint selection or
early stopping.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from spectramr.pipelines.test_pass import report_sinks_detached

logger = logging.getLogger(__name__)

__all__ = ["REAL_VAL_SPLIT", "run_real_validation"]

#: The key of the loader in ``pipeline.data_loaders``, and the split name of its pass.
REAL_VAL_SPLIT = "val_real"


def run_real_validation(
    run_pass: Callable[..., dict[str, Any]], pipeline: Any, *args: Any, **kwargs: Any
) -> dict[str, float]:
    """``val_real_<m>`` of the real loader, when the run has one and this is the ``val`` pass.

    ``args`` and ``kwargs`` are those of ``run_pass`` after the pipeline.
    """
    loaders = getattr(pipeline, "data_loaders", None)
    if kwargs.get("split", "val") != "val" or not isinstance(loaders, Mapping):
        return {}
    if REAL_VAL_SPLIT not in loaders:
        return {}
    return _score(run_pass, pipeline, *args, **kwargs)


def _score(
    run_pass: Callable[..., dict[str, Any]],
    pipeline: Any,
    strategy: Any,
    iteration: int,
    epoch: int,
    logging_service: Any,
    output_paths: Mapping[str, Any] | None = None,
    metrics_service: Any = None,
    tb_writer: Any = None,
    csv_file: Any = None,
    split: str = "val",
) -> dict[str, float]:
    del metrics_service, split  # the real pass renders no images
    paths = dict(output_paths or {})
    if run_dir := paths.get("run_output_dir"):
        paths["run_output_dir"] = str(Path(run_dir) / REAL_VAL_SPLIT)
    if csv_file is not None:
        csv_file = Path(csv_file).parent / REAL_VAL_SPLIT / Path(csv_file).name
    # The condition probe grades simulated cells: a measured batch has none.
    with report_sinks_detached(strategy, "_condition_probe"):
        metrics = run_pass(
            pipeline, strategy, iteration, epoch, None, paths or None,
            csv_file=csv_file, split=REAL_VAL_SPLIT,
        )  # fmt: skip
    named = {f"{REAL_VAL_SPLIT}_{k.removeprefix('val_')}": v for k, v in metrics.items()}
    line = " | ".join(f"{k}: {v:.4f}" for k, v in named.items())
    logger.info("[VAL real] iter %d %s", iteration, line)
    if logging_service:
        logging_service.log_info(f"[VAL real] {line}")
    if tb_writer:
        tb_writer.scalars(named, iteration, REAL_VAL_SPLIT)
    return named
