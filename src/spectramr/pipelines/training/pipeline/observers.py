"""Phase 9: the TensorBoard writer, the report-case recorder and the per-case metric sink."""

from typing import Any

import yaml

from spectramr.pipelines.training.pipeline.state import PipelineRun


def open_observers(run: PipelineRun) -> None:
    _is_rank_zero = run._is_rank_zero
    config = run.config
    logging_service = run.logging_service
    run_dir = run.run_dir
    start_iteration = run.start_iteration
    strategy = run.strategy
    # 9b. TensorBoard — the run's single writer.
    #
    # Deliberately after resume: `purge_step=start_iteration` drops the events a
    # crashed run wrote past the checkpoint, so a resumed chart continues rather
    # than folding back on itself.
    #
    # DDP: only rank 0 owns it; otherwise every rank writes the same event dir
    # and the scalars interleave. A non-zero rank gets a writer that is falsy
    # and whose every method is a no-op, so the `if tb_writer:` guards at the
    # write sites keep their exact previous meaning.
    tb_writer = logging_service.open_tensorboard(
        run_dir,
        config.logging,
        is_rank_zero=_is_rank_zero,
        start_iteration=start_iteration,
    )
    if tb_writer:
        logging_service.log_info(f"TensorBoard logging to: {tb_writer.event_dir}")
        # Provenance travels with the events: a TensorBoard pointed at a bare
        # event dir can still answer what produced the curve.
        tb_writer.text(
            "run/config",
            "```yaml\n" + yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False) + "\n```",
        )

    _report_recorder = _build_report_case_recorder(config, strategy)
    _per_case_sink = _build_per_case_metric_sink(config, strategy)
    run._per_case_sink = _per_case_sink
    run._report_recorder = _report_recorder
    run.tb_writer = tb_writer


def _build_report_case_recorder(config: Any, strategy: Any):
    """Build + attach a ReportCaseRecorder when reporting + recording are on.

    Returns the recorder (also attached to ``strategy._report_case_recorder``)
    or None when disabled.
    """
    reporting = getattr(config, "reporting", None)
    if reporting is None or not getattr(reporting, "enabled", False):
        return None
    logging_s = getattr(config, "logging", None)
    if logging_s is not None and not (logging_s.report_cases.enabled if logging_s else True):
        return None
    try:
        from spectramr.core.metrics.metric_directions import METRIC_HIGHER_IS_BETTER
        from spectramr.infrastructure.reporting.cases.recorder import ReportCaseRecorder
    except Exception:
        return None
    validation = getattr(config, "validation", None)
    primary = (validation.scoring.primary if validation else "psnr") or "psnr"
    recorder = ReportCaseRecorder(
        n_cases=getattr(reporting, "n_report_cases", 6),
        selection=getattr(reporting, "case_selection", "best_median_worst"),
        primary_metric=primary,
        higher_is_better=METRIC_HIGHER_IS_BETTER.get(primary, True),
        record_volumes=getattr(reporting, "record_volumes", False),
    )
    try:
        strategy._report_case_recorder = recorder
    except Exception:
        return None
    return recorder


def _build_per_case_metric_sink(config: Any, strategy: Any):
    """Build + attach a PerCallMetricSink when reporting + per-case CSV are on.

    Independent of the (bounded) ReportCaseRecorder gate so the unbounded
    ``per_call_metrics.csv`` is produced even when ``n_report_cases=0``. Returns
    the sink (also attached to ``strategy._per_case_metric_sink``) or None.
    """
    reporting = getattr(config, "reporting", None)
    if reporting is None or not getattr(reporting, "enabled", False):
        return None
    if not getattr(reporting, "per_call_metrics", True):
        return None
    try:
        from spectramr.infrastructure.reporting.cases.metric_sink import PerCallMetricSink
    except Exception:
        return None
    sink = PerCallMetricSink(enabled=True)
    try:
        strategy._per_case_metric_sink = sink
    except Exception:
        return None
    return sink
