"""``r2_chd``: the calibrated-hallucination-detection certificate as a checkpoint operation."""

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.r2_chd_op import R2CHDOpConfig, R2CHDReport
from spectramr.infrastructure.calibration.chd_payload import chd_payload
from spectramr.infrastructure.calibration.cohort import subject_split
from spectramr.infrastructure.checkpoint_ops.certificate_io import (
    provenance_of,
    refuse_unsupported_inputs,
    state_with_certificate,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult


@register_checkpoint_op(
    "r2_chd",
    stage=LifecycleStage.CALIBRATE,
    config=R2CHDOpConfig,
    report=R2CHDReport,
    loaders=("calibration",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves", "calibration_split_disjoint"),
)
class R2CHD:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Hallucination threshold of a frozen reconstructor, fit on the subject-split calibration half.

        SPEC-LIFECYCLE-001 U2. Loads ``block.weight_part``; output state = source +
        ``ops['r2_chd']['chd_threshold']`` + ``manifest.certificates.r2_chd``. One forward pass per
        batch under ``no_grad``; the loader is read once and split by subject on the host.
        """
        refuse_unsupported_inputs(ctx)
        block: R2CHDOpConfig = ctx.config  # type: ignore[assignment]
        ctx.load_weights(0, block.weight_part)
        calib, test, split_info = subject_split(list(ctx.loaders["calibration"]), block.seed)
        certificate = chd_payload(
            ctx.model,
            calib,
            test,
            split_info,
            beta=block.beta,
            delta=block.delta,
            n_calibration=block.n_calibration,
            foreground_threshold=block.foreground_threshold,
            device=ctx.device,
            checkpoint_path=str(ctx.source_paths[0]),
        )
        provenance = provenance_of(ctx, weight_part=block.weight_part, seed=block.seed)
        threshold = torch.tensor(float(certificate["threshold"]), dtype=torch.float64)
        state = state_with_certificate(
            ctx.sources[0], "r2_chd", certificate, provenance, {"chd_threshold": threshold}
        )
        report = R2CHDReport(
            certificate=certificate,
            weights_sha256=provenance["weights_sha256"],
            weight_part=block.weight_part,
            seed=block.seed,
            calibration_manifest_sha256=provenance["calibration_manifest_sha256"],
        )
        return OperationResult(state=state, report=report)
