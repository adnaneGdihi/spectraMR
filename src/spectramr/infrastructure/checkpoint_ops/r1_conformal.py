"""``r1_conformal``: the R1 conformal diagnostic-coverage certificate as a checkpoint operation."""

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.r1_conformal_op import R1ConformalOpConfig, R1ConformalReport
from spectramr.infrastructure.calibration.cohort import subject_split
from spectramr.infrastructure.calibration.r1_conformal_payload import r1_conformal_payload
from spectramr.infrastructure.checkpoint_ops.certificate_io import (
    provenance_of,
    refuse_unsupported_inputs,
    state_with_certificate,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult


@register_checkpoint_op(
    "r1_conformal",
    stage=LifecycleStage.CALIBRATE,
    config=R1ConformalOpConfig,
    report=R1ConformalReport,
    loaders=("calibration",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves", "calibration_split_disjoint"),
)
class R1Conformal:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Split-conformal band of a frozen reconstructor on the subject-split calibration loader.

        SPEC-LIFECYCLE-001 U2. Loads ``block.weight_part``; output state = source +
        ``ops['r1_conformal']`` (the quantile) + ``manifest.certificates.r1_conformal``. One forward
        pass per batch under ``no_grad``; the loader is read once and split by subject on the host.
        """
        refuse_unsupported_inputs(ctx)
        block: R1ConformalOpConfig = ctx.config  # type: ignore[assignment]
        ctx.load_weights(0, block.weight_part)
        batches = list(ctx.loaders["calibration"])
        calib, test, split_info = subject_split(batches, block.seed)
        certificate = r1_conformal_payload(
            ctx.model,
            calib,
            test,
            split_info,
            score_fn=block.score_fn,
            alpha=block.alpha,
            foreground_threshold=block.foreground_threshold,
            n_calibration=block.n_calibration,
            marker_basis_path=block.marker_basis_path,
            device=ctx.device,
            checkpoint_path=str(ctx.source_paths[0]),
        )
        provenance = provenance_of(
            ctx,
            weight_part=block.weight_part,
            seed=block.seed,
            marker_basis_path=block.marker_basis_path,
        )
        quantile = torch.tensor(float(certificate["quantile"]), dtype=torch.float64)
        state = state_with_certificate(
            ctx.sources[0], "r1_conformal", certificate, provenance, {"quantile": quantile}
        )
        report = R1ConformalReport(
            certificate=certificate,
            weights_sha256=provenance["weights_sha256"],
            weight_part=block.weight_part,
            seed=block.seed,
            calibration_manifest_sha256=provenance["calibration_manifest_sha256"],
        )
        return OperationResult(state=state, report=report)
