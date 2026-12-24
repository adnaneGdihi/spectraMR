"""Post-training calibration hooks and the calibration-split config rewrite."""

import json
from pathlib import Path
from typing import Any

import torch

from spectramr.data.plane.device_host import host_batches


def _maybe_run_calibration(strategy, pipeline, output_paths, logging_service) -> None:
    """Post-training certification hook for conformal / calibration strategies.

    A strategy that exposes ``run_calibration(dataloader)`` (the conformal,
    equivariance-conformal, and exchangeability arms) computes its coverage /
    certificate AFTER the reconstructor is trained — there is no per-step loss to
    optimise (``train_step`` returns ``[]``). Until this hook existed those arms
    ran the standard train loop and NEVER produced their declared primary metric
    (``coverage_at_alpha`` / exchangeability p-value) — the certification harness
    was inert (``run_calibration`` had zero call sites). This dispatches it on the
    validation loader and stamps the report into the run dir (pitfall #15: an
    advertised certificate must be produced + recorded). Self-guarded so a
    non-calibration run is untouched.

    **Fail-loud (2026-07-03, mrixfields_b17_dice_risk_calibration).** Every
    strategy that reaches this hook is *certify-only* — ``train_step`` returns
    ``[]`` and no gradient step ever runs, so the certificate is the arm's SOLE
    deliverable. The hook used to swallow a ``run_calibration`` failure (and a
    missing validation loader) into a warning while the run still reported
    ``success: True`` — a facade certificate (pitfall #16) and a
    "passed-with-warnings" (pitfall #10). It now RAISES: the exception escapes
    ``TrainingLoop.run`` and ``run_training_pipeline`` records ``success: False``
    (b17's real failure was its producer checkpoint never existing because the
    ``->7T`` synthesiser arm crashed on a missing data root). The original cause
    is preserved via ``raise ... from exc``.
    """
    run_calibration = getattr(strategy, "run_calibration", None)
    if not callable(run_calibration):
        return
    val_loader = None
    try:
        val_loader = pipeline.data_loaders.get("val")
    except Exception:
        val_loader = None
    if val_loader is None:
        # A certify-only arm cannot produce its certificate without a
        # calibration cohort — fail loud rather than report a facade success.
        raise RuntimeError(
            "calibration hook: no validation loader; a certify-only calibration "
            "arm cannot produce its certificate without a calibration cohort."
        )
    try:
        reports = run_calibration(host_batches(val_loader))
    except Exception as exc:
        raise RuntimeError(
            "calibration hook: run_calibration failed — the certificate is this "
            f"certify-only arm's sole deliverable, so the run fails ({exc})."
        ) from exc
    if output_paths and output_paths.get("run_output_dir"):
        target = Path(output_paths["run_output_dir"]) / "calibration_report.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(reports, indent=2, default=str))
        if logging_service:
            logging_service.log_info(
                f"✓ calibration hook: {len(reports or {})} certificate(s) → {target}"
            )


def _calibration_split_if_calibrating(config: Any) -> Any:
    """A ``--calibrate-residual`` pass validates on the calibration split, checked disjoint first."""
    from spectramr.config.schemas.residual_sampling import residual_calibrating

    validation = getattr(config, "validation", None)
    if not residual_calibrating(getattr(validation, "sampling", None)):
        return config
    from spectramr.core.topology import resolve_world_size
    from spectramr.infrastructure.calibration.residual_calibration import (
        calibration_pass_settings,
    )

    # Each rank would fit its own validation shard and race to write one artifact.
    ranks = resolve_world_size()[0]
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        ranks = max(ranks, torch.distributed.get_world_size())
    if ranks > 1:
        raise ValueError(
            f"validation.sampling.residual.calibrate runs on {ranks} processes; the calibration "
            "pass is single-GPU, single-process (one rank fits every subject's sums and writes "
            "the artifact). Launch it with one GPU and no torchrun."
        )
    return calibration_pass_settings(config)


def _finish_residual_calibration(
    strategy: Any, result: dict[str, Any], logging_service: Any
) -> None:
    """Fit and write the Stage A artifact after a successful calibration pass; stamp its path."""
    finish = getattr(strategy, "finish_residual_calibration", None)
    if not callable(finish) or result.get("success") is False:
        return
    path = finish()
    if isinstance(path, str):
        result["residual_calibration"] = path
        logging_service.log_info(f"[ResidualCalibration] artifact: {path}")
