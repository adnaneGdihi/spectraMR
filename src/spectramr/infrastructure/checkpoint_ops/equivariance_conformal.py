"""``equivariance_conformal``: the equivariance-defect conformal certificate as a checkpoint operation."""

from collections.abc import Callable

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.equivariance_conformal_op import (
    EquivarianceConformalOpConfig,
    EquivarianceConformalReport,
)
from spectramr.core.validation_fingerprint import checksum_parameters
from spectramr.infrastructure.calibration.equivariance_conformal_scoring import (
    run_equivariance_calibration,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.runner_io import manifest_sha256
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult


def _frozen_reconstructor(model: torch.nn.Module) -> Callable[..., torch.Tensor]:
    """``G(y[, csm]) -> image`` with the weights frozen and the output detached."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def _fn(y: torch.Tensor, csm: torch.Tensor | None = None) -> torch.Tensor:
        return (model(y) if csm is None else model(y, csm)).detach()

    return _fn


@register_checkpoint_op(
    "equivariance_conformal",
    stage=LifecycleStage.CALIBRATE,
    config=EquivarianceConformalOpConfig,
    report=EquivarianceConformalReport,
    loaders=("calibration",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves", "calibration_split_disjoint"),
)
class EquivarianceConformal:
    max_sources = 1

    @staticmethod
    def loaders_for(block: EquivarianceConformalOpConfig) -> tuple[str, ...]:
        """The held-out split also needs the test loader."""
        return (
            ("calibration", "test")
            if block.exchangeability_split == "held_out"
            else ("calibration",)
        )

    def run(self, ctx: OperationContext) -> OperationResult:
        """Certify a frozen reconstructor by its equivariance defect on the calibration loader.

        SPEC-LIFECYCLE-001 U2. Loads ``block.weight_part`` (the generator part, as the strategy
        did). Output state = source + ``ops['equivariance_conformal']`` (the quantile) +
        ``manifest.certificates.equivariance_conformal``. One forward pass per rotation per
        batch under ``no_grad``; one device-to-host copy per loader; the certificate is
        computed once, on the host.
        """
        block: EquivarianceConformalOpConfig = ctx.config  # type: ignore[assignment]
        source = ctx.sources[0]
        manifest = source["meta"]["manifest"]
        ctx.load_weights(0, block.weight_part)
        weights_sha = checksum_parameters(ctx.model, list(ctx.model.state_dict()))
        certificate = run_equivariance_calibration(
            _frozen_reconstructor(ctx.model),
            ctx.loaders["calibration"],
            alpha=block.alpha,
            num_rotations=block.num_rotations_K,
            group=block.group,
            seed=block.seed,
            max_shift_px=block.max_shift_px,
            device=ctx.device,
            exchangeability_test=block.exchangeability_test,
            exchangeability_ks_pvalue_threshold=block.exchangeability_ks_pvalue_threshold,
            exchangeability_split=block.exchangeability_split,
            test_dataloader=ctx.loaders.get("test"),
        )
        held_out = block.exchangeability_split == "held_out"
        calibration_sha = manifest_sha256("calibration", ctx.settings)
        test_sha = manifest_sha256("test", ctx.settings) if held_out else None
        provenance = {
            "weights_sha256": weights_sha,
            "weight_part": block.weight_part,
            "seed": block.seed,
            "calibration_manifest_sha256": calibration_sha,
            "test_manifest_sha256": test_sha,
        }
        certificates = {
            **manifest.get("certificates", {}),
            "equivariance_conformal": {**certificate, "provenance": provenance},
        }
        quantile = torch.tensor(float(certificate["quantile"]), dtype=torch.float64)
        state = {
            **source,
            "meta": {**source["meta"], "manifest": {**manifest, "certificates": certificates}},
            "ops": {**source.get("ops", {}), "equivariance_conformal": {"quantile": quantile}},
        }
        report = EquivarianceConformalReport(
            certificate=certificate,
            weights_sha256=weights_sha,
            weight_part=block.weight_part,
            seed=block.seed,
            calibration_manifest_sha256=calibration_sha,
            test_manifest_sha256=test_sha,
        )
        return OperationResult(state=state, report=report)  # type: ignore[arg-type]
