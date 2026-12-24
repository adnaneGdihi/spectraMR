"""``dice_risk``: the B-1.7 Dice-risk (RCPS) certificate as a checkpoint operation."""

import torch

from spectramr.config.schemas.dice_risk_op import DiceRiskOpConfig, DiceRiskReport
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.calibration.dice_risk_payload import dice_risk_payload
from spectramr.infrastructure.checkpoint_ops.certificate_io import (
    provenance_of,
    refuse_unsupported_inputs,
    state_with_certificate,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult


@register_checkpoint_op(
    "dice_risk",
    stage=LifecycleStage.CALIBRATE,
    config=DiceRiskOpConfig,
    report=DiceRiskReport,
    loaders=("calibration",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves", "calibration_split_disjoint"),
)
class DiceRisk:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Hoeffding upper bound on the expected Dice-risk of the source synthesiser.

        SPEC-LIFECYCLE-001 U2. Loads ``block.weight_part``; output state = source +
        ``ops['dice_risk']['dice_risk_certificate']`` (the bound) + ``manifest.certificates.dice_risk``.
        One forward pass per batch under ``no_grad``; the loader is read once.
        """
        refuse_unsupported_inputs(ctx)
        block: DiceRiskOpConfig = ctx.config  # type: ignore[assignment]
        ctx.load_weights(0, block.weight_part)
        certificate = dice_risk_payload(
            ctx.model,
            list(ctx.loaders["calibration"]),
            alpha=block.alpha,
            delta=block.delta,
            segmenter_backend=block.segmenter_backend,
            n_classes=block.n_classes,
            independence_unit=block.independence_unit,
            device=ctx.device,
            checkpoint_path=str(ctx.source_paths[0]),
        )
        provenance = provenance_of(
            ctx,
            weight_part=block.weight_part,
            seed=None,
            segmenter_backend=block.segmenter_backend,
        )
        bound = torch.tensor(float(certificate["certified_risk_upper_bound"]), dtype=torch.float64)
        state = state_with_certificate(
            ctx.sources[0], "dice_risk", certificate, provenance, {"dice_risk_certificate": bound}
        )
        report = DiceRiskReport(
            certificate=certificate,
            weights_sha256=provenance["weights_sha256"],
            weight_part=block.weight_part,
            calibration_manifest_sha256=provenance["calibration_manifest_sha256"],
        )
        return OperationResult(state=state, report=report)
