"""``pac_bayes``: the R5 PAC-Bayes generalisation certificate as a checkpoint operation."""

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.pac_bayes_op import PACBayesOpConfig, PACBayesReport
from spectramr.infrastructure.calibration.pac_bayes_payload import pac_bayes_payload
from spectramr.infrastructure.checkpoint_ops.certificate_io import (
    provenance_of,
    refuse_unsupported_inputs,
    source_part,
    state_with_certificate,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.stage_digest import state_checksum
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult


@register_checkpoint_op(
    "pac_bayes",
    stage=LifecycleStage.CALIBRATE,
    config=PACBayesOpConfig,
    report=PACBayesReport,
    loaders=("calibration",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves", "calibration_split_disjoint"),
)
class PACBayes:
    max_sources = 2

    def run(self, ctx: OperationContext) -> OperationResult:
        """McAllester bound of the posterior (source 0) against the prior (source 1).

        SPEC-LIFECYCLE-001 U2. The output state is source 0 + ``ops['pac_bayes']['pac_bayes_certificate']``
        + ``manifest.certificates.pac_bayes``. ``num_mc_samples`` forward passes per batch under
        ``no_grad``; the loader is read once; one device-to-host copy of each weight set.
        """
        refuse_unsupported_inputs(ctx)
        block: PACBayesOpConfig = ctx.config  # type: ignore[assignment]
        if len(ctx.sources) != 2:
            raise ValueError(
                "pac_bayes needs two sources: the posterior then the prior checkpoint."
            )
        prior = source_part(ctx, 1, block.weight_part)
        ctx.load_weights(0, block.weight_part)
        certificate = pac_bayes_payload(
            ctx.model,
            prior,
            list(ctx.loaders["calibration"]),
            delta=block.delta,
            mc_delta=block.mc_delta,
            tv_tolerance_tau=block.tv_tolerance_tau,
            loss_bound_M=block.loss_bound_M,
            kl_estimator=block.kl_estimator,
            posterior_sigma=block.posterior_sigma,
            prior_sigma=block.prior_sigma,
            num_mc_samples=block.num_mc_samples,
            risk_loss=block.risk_loss,
            loss_out_of_range=block.loss_out_of_range,
            independence_unit=block.independence_unit,
            seed=block.seed,
            device=ctx.device,
            checkpoint_path=str(ctx.source_paths[0]),
            prior_checkpoint_path=str(ctx.source_paths[1]),
        )
        prior_sha = state_checksum(prior)
        provenance = provenance_of(
            ctx, weight_part=block.weight_part, seed=block.seed, prior_weights_sha256=prior_sha
        )
        bound = torch.tensor(float(certificate["bound"]), dtype=torch.float64)
        state = state_with_certificate(
            ctx.sources[0], "pac_bayes", certificate, provenance, {"pac_bayes_certificate": bound}
        )
        report = PACBayesReport(
            certificate=certificate,
            weights_sha256=provenance["weights_sha256"],
            prior_weights_sha256=prior_sha,
            weight_part=block.weight_part,
            seed=block.seed,
            calibration_manifest_sha256=provenance["calibration_manifest_sha256"],
        )
        return OperationResult(state=state, report=report)
