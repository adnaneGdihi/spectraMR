"""``fit_ood_gate``: fit the conformal OOD gate on the verified calibration loader (SPEC-LIFECYCLE-001 U2)."""

from typing import Any

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.ood_gate import FitOODGateConfig, FitOODGateReport
from spectramr.core.validation_fingerprint import checksum_parameters
from spectramr.data.precision import require_device_lift_route
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.ood_gate import ConformalOODGate
from spectramr.infrastructure.calibration.ood_gate_runtime import (
    VolumeResidualSums,
    measured_triplet,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.runner_io import manifest_sha256
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult
from spectramr.infrastructure.checkpointing.release import released_part

#: The calibration pass is retrospective: the loader undersamples a fully sampled volume.
INPUT_SAMPLING = "retrospective"
UNSEEN_GROUP = "reject"


def _volume_scores(ctx: OperationContext) -> tuple[list[str], torch.Tensor]:
    """One ``ndcr`` per volume, pooled over its slices; sums stay on device, one host read per run."""
    require_device_lift_route("OOD-gate fitting (checkpoint operation)")
    sums = VolumeResidualSums()
    ctx.model.eval()
    with torch.no_grad():
        for batch in ctx.loaders["calibration"]:
            fids = batch["file_id"]
            output = ctx.model(batch["input"].to(ctx.device))
            if len(fids) != 1 or output.shape[0] != 1:
                raise ConfigurationError("the calibration loader must serve one slice per batch.")
            k_pred, y, mask = measured_triplet(str(fids[0]), output, batch, None, "calibration")
            sums.add(str(fids[0]), k_pred, y, mask)
    return sums.scores()


def _refuse_unwired(block: FitOODGateConfig) -> None:
    if block.score != "ndcr":
        raise ConfigurationError(f"fit_ood_gate.score {block.score!r}: only 'ndcr' is wired.")
    if block.aggregation != "pooled":
        raise ConfigurationError(
            "fit_ood_gate.aggregation 'max' is not wired: predict pools each volume's residual sums."
        )
    if block.groups is not None:
        raise ConfigurationError(
            "a grouped fit needs each volume's field strength, which the calibration batch does not "
            "carry yet (and predict refuses a grouped gate); declare no groups."
        )


@register_checkpoint_op(
    "fit_ood_gate",
    stage=LifecycleStage.CALIBRATE,
    config=FitOODGateConfig,
    report=FitOODGateReport,
    loaders=("calibration",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves",),
)
class FitOODGate:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Score the calibration volumes with the released weights, fit one gate, stamp it.

        SPEC-LIFECYCLE-001 U2. Output state = source + ``ops['fit_ood_gate']`` + ``meta['manifest']
        ['calibration']``. The only ``ConformalOODGate`` construction site (rule 26). One forward per
        calibration slice, one host sync at the end.
        """
        block: FitOODGateConfig = ctx.config  # type: ignore[assignment]
        _refuse_unwired(block)
        source = ctx.sources[0]
        manifest = source["meta"]["manifest"]
        signature = source["meta"].get("transform_signature")
        if not signature:
            raise ConfigurationError(
                "the source records no transform_signature to stamp the gate with."
            )
        parts = {*source["models"], *(["ema"] if source.get("ema") else [])}
        part, _ = released_part(source["meta"], parts, use_ema_override=None)
        ctx.load_weights(0, part)
        weights_sha = checksum_parameters(ctx.model, list(ctx.model.state_dict()))
        ids, scores = _volume_scores(ctx)
        degenerate = float((scores < 1e-6).to(torch.float64).mean())
        gate = ConformalOODGate(block.alpha, None).fit(scores, None)
        stamps: dict[str, Any] = {
            "score": block.score,
            "aggregation": block.aggregation,
            "unseen_group": UNSEEN_GROUP,
            "weights_sha256": weights_sha,
            "input_sampling": INPUT_SAMPLING,
            "transform_signature": signature,
        }
        section = {**gate.to_manifest(), **stamps}
        state = {
            **source,
            "meta": {**source["meta"], "manifest": {**manifest, "calibration": section}},
            "ops": {**source.get("ops", {}), "fit_ood_gate": gate.ops_tensors()},
        }
        under = ctx.settings.undersampling
        report = FitOODGateReport(
            alpha=gate.alpha,
            score=block.score,
            aggregation=block.aggregation,
            num_volumes=len(ids),
            groups={},
            unseen_group=UNSEEN_GROUP,
            min_group_size=gate.size_floor,
            table_sha256=section["table_sha256"],
            degenerate_fraction=degenerate,
            weights_sha256=weights_sha,
            input_sampling=INPUT_SAMPLING,
            transform_signature=signature,
            calibration_manifest_sha256=manifest_sha256("calibration", ctx.settings),
            split_check={"status": "verified", "key_kind": "subject_id"},
            num_subjects=len(ids),
            unit="one volume per file_id",
            acceleration=float(under.base_acceleration),
            mask_family=str(under.acceleration_type),
        )
        return OperationResult(state=state, report=report)  # type: ignore[arg-type]
