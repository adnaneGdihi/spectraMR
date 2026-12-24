"""``phys_residual_conformal``: the PR-CC physics-residual certificate as a checkpoint operation."""

from collections.abc import Callable
from typing import Any

import torch

from spectramr.accelerator import seed_everything
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.phys_residual_op import (
    PhysResidualConformalOpConfig,
    PhysResidualConformalReport,
)
from spectramr.core.validation_fingerprint import checksum_parameters
from spectramr.infrastructure.calibration.phys_residual_calibration import (
    run_phys_residual_calibration,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.runner_io import manifest_sha256
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult


def _param_map_fn(model: torch.nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    """The frozen estimator ``x -> (rho, T1, T2)``: ``predict_parameters`` or a 3-channel forward."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def _fn(x: torch.Tensor) -> torch.Tensor:
        if hasattr(model, "predict_parameters"):
            pd, t1, t2 = model.predict_parameters(x)
            return torch.cat([pd, t1, t2], dim=1).detach()
        out = model(x)
        if out.ndim >= 2 and out.shape[1] == 3:
            return out.detach()
        raise ValueError(
            "PR-CC base model must output (rho, T1, T2) parameter maps via predict_parameters() "
            f"or a 3-channel forward; got output shape {tuple(out.shape)}."
        )

    return _fn


def _quantile_tensors(certificate: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The fitted quantiles as float64 tensors: the part of the calibration the checkpoint carries."""
    tensors = {"quantile": torch.tensor(float(certificate["quantile"]), dtype=torch.float64)}
    for field, q in certificate["per_field_quantile"].items():
        tensors[f"per_field_quantile/{field}"] = torch.tensor(float(q), dtype=torch.float64)
    return tensors


@register_checkpoint_op(
    "phys_residual_conformal",
    stage=LifecycleStage.CALIBRATE,
    config=PhysResidualConformalOpConfig,
    report=PhysResidualConformalReport,
    loaders=("calibration",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves", "calibration_split_disjoint"),
)
class PhysResidualConformal:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Certify the physics residual of a frozen parameter estimator on the calibration loader.

        SPEC-LIFECYCLE-001 U2. Loads ``block.weight_part`` (the generator part, as the strategy
        did, never the released/EMA part). Output state = source + ``ops['phys_residual_conformal']``
        (the fitted quantiles) + ``manifest.certificates.phys_residual_conformal``. One forward per
        calibration batch under ``no_grad``; the certificate is computed once, on the host.
        """
        block: PhysResidualConformalOpConfig = ctx.config  # type: ignore[assignment]
        source = ctx.sources[0]
        manifest = source["meta"]["manifest"]
        ctx.load_weights(0, block.weight_part)
        weights_sha = checksum_parameters(ctx.model, list(ctx.model.state_dict()))
        seed_everything(block.seed)
        certificate = run_phys_residual_calibration(
            _param_map_fn(ctx.model),
            ctx.loaders["calibration"],
            alpha=block.alpha,
            acquisition={"TR": block.tr_ms, "TE": block.te_ms, "TI": block.ti_ms},
            contrast_type=block.contrast_type,
            stratify_by=block.stratify_by,
            calibration_fraction=block.calibration_fraction,
            device=ctx.device,
            default_b0=block.default_b0,
        )
        manifest_hash = manifest_sha256("calibration", ctx.settings)
        provenance = {
            "weights_sha256": weights_sha,
            "weight_part": block.weight_part,
            "seed": block.seed,
            "default_b0": block.default_b0,
            "calibration_manifest_sha256": manifest_hash,
        }
        certificates = {
            **manifest.get("certificates", {}),
            "phys_residual_conformal": {**certificate, "provenance": provenance},
        }
        state = {
            **source,
            "meta": {**source["meta"], "manifest": {**manifest, "certificates": certificates}},
            "ops": {
                **source.get("ops", {}),
                "phys_residual_conformal": _quantile_tensors(certificate),
            },
        }
        report = PhysResidualConformalReport(
            certificate=certificate,
            weights_sha256=weights_sha,
            weight_part=block.weight_part,
            seed=block.seed,
            default_b0=block.default_b0,
            calibration_manifest_sha256=manifest_hash,
        )
        return OperationResult(state=state, report=report)  # type: ignore[arg-type]
