r"""End-of-experiment reporting pipeline.

Per-experiment figure + table generation aligned with the design
specified in `TODO/report_step` (Phases 0-6, Parts A/B/C). Driven by
`generate_report(experiment_dir, ...)` and called automatically from
`spectramr.pipelines.train.run_training_pipeline` when
``ReportingSettings.enabled`` is True.

The exports resolve on first access: the training pipeline imports ``run_hook`` at
start-up, and an eager ``__init__`` charged pandas, matplotlib and sklearn (about
1,000 modules) to every launch. The plotter and table registries fill inside
``plotters/__init__`` and ``tables/__init__``, which ``pipeline`` imports, so
resolving ``generate_report`` still populates them.
"""

from __future__ import annotations

import importlib
from typing import Any

#: Export name -> submodule that defines it.
_EXPORTS = {
    "aggregate": "aggregator",
    "aggregate_many": "aggregator",
    "discover_artifacts": "aggregator",
    "discover_run_dirs": "batch",
    "generate_reports": "batch",
    "RunMetadata": "metadata",
    "detect_metadata": "metadata",
    "stamp_figure": "metadata",
    "write_sidecar": "metadata",
    "TASK_PRESETS": "pipeline",
    "generate_report": "pipeline",
    "METHOD_COLOURS": "style",
    "OKABE_ITO": "style",
    "colour_for": "style",
    "use_default_style": "style",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
