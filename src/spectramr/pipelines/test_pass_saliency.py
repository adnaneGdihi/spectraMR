"""The k-space line-saliency diagnostic of the test pass, split from :mod:`spectramr.pipelines.test_pass`."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from spectramr.core.seeding import seed_stamp
from spectramr.core.topology import resolve_world_size
from spectramr.infrastructure.training.kspace_line_saliency_recorder import (
    ID_COLUMNS,
    KSpaceLineSaliencyRecorder,
)
from spectramr.infrastructure.training.kspace_line_saliency_sampler import (
    SamplerLineSaliencyRecorder,
)
from spectramr.infrastructure.training.kspace_line_saliency_settings import (
    applied_settings,
    kspace_line_saliency_admission,
)
from spectramr.pipelines.test_pass_rows import case_id

#: Per probed line, and per probed slice, of the k-space line saliency diagnostic.
LINE_SALIENCY_CSV = "kspace_line_saliency.csv"
LINE_SALIENCY_SLICES_CSV = "kspace_line_saliency_slices.csv"


def refuse_kspace_line_saliency_at_launch(
    config: Any, strategy: Any, *, is_sanity_check: bool, validate_only: bool
) -> None:
    """Refuse ``logging.diagnostics.kspace_line_saliency`` before training where it cannot run."""
    if _line_saliency_knob(config) is None:
        return
    verdict = kspace_line_saliency_admission(
        config,
        strategy,
        world_size=resolve_world_size()[0],
        sanity_check=is_sanity_check,
        validate_only=validate_only,
    )
    if not verdict.admitted:
        raise ValueError(f"logging.diagnostics.kspace_line_saliency: {verdict.reason}.")


def _line_saliency_knob(config: Any) -> Any:
    diagnostics = getattr(getattr(config, "logging", None), "diagnostics", None)
    knob = getattr(diagnostics, "kspace_line_saliency", None)
    return knob if knob is not None and knob.enabled is True else None


def _line_saliency_recorder(config: Any, strategy: Any) -> KSpaceLineSaliencyRecorder | None:
    knob = _line_saliency_knob(config)
    if knob is None:
        return None
    applied = applied_settings(
        knob, config, str(getattr(strategy, "kspace_line_saliency_forward", "undeclared"))
    )
    common = {
        "pe_dim": config.data.acquisition.phase_encode_axis,
        "max_slices": applied.max_slices,
        "line_stride": applied.line_stride,
        "chunk": applied.chunk,
    }
    if applied.forward_kind == "sampler":
        recorder: KSpaceLineSaliencyRecorder = SamplerLineSaliencyRecorder(
            cascade_rung=applied.cascade_rung, **common
        )
    else:
        # The fully sampled k-space gets the validation preprocessing the input got.
        from spectramr.pipelines.training.validation.staging import _preprocess_validation_tensor

        recorder = KSpaceLineSaliencyRecorder(
            prepare_full=lambda t: _preprocess_validation_tensor(t, config), **common
        )
    recorder.applied = applied.as_dict()
    return recorder


def _write_line_saliency(
    recorder: KSpaceLineSaliencyRecorder, out_dir: Path, strategy: Any
) -> tuple[dict[str, Any], str | None]:
    """Write the per-line and per-slice CSVs; returns the record and the refusal, if any."""
    error = recorder.refusal
    if error is None and not recorder.slices:
        error = (
            f"logging.diagnostics.kspace_line_saliency: {type(strategy).__name__} probed no "
            "test slice; its validation_step does not feed the recorder."
        )
    for name, rows in (
        (LINE_SALIENCY_CSV, recorder.rows),
        (LINE_SALIENCY_SLICES_CSV, recorder.slices),
    ):
        (out_dir / name).unlink(missing_ok=True)
        if not rows:
            continue
        with (out_dir / name).open("w", newline="") as handle:
            stamp = seed_stamp()
            fields = ["case_id", *ID_COLUMNS, *(k for k in rows[0] if k not in ID_COLUMNS), *stamp]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows({"case_id": case_id(row), **row, **stamp} for row in rows)
    return {
        "refused": error,
        "csv": LINE_SALIENCY_CSV,
        "slices_csv": LINE_SALIENCY_SLICES_CSV,
        "n_slices": len(recorder.slices),
        "n_rows": len(recorder.rows),
        "forward_calls": recorder.forwards,
        "pe_axis": recorder.pe_dim,
        "applied": recorder.applied,
        "notes": sorted(set(recorder.notes))[:10],
        "error": "nrmse in the validation scoring frame",
    }, error
